# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 text inference import with independently owned decode state."""

from collections import Counter
import os
from pathlib import Path
from math import prod

from flagmega.artifacts.source_layout import nvfp4_bank
from flagmega.errors import ImporterError
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
from flagmega.importer.qwen4_moe.modelopt import (
    expert_ranges, quantized_layers, ranked_resident_experts, validate_quantization,
)
from flagmega.importer.checkpoint import checkpoint_from_path
from flagmega.importer.qwen3_5_moe.decoder import build_moe
from flagmega.importer.qwen4_moe.config import Qwen4MoeConfig
from flagmega.importer.qwen4_moe.decoder import (
    INT8_BLOCK_K, dense_shared_expert, full_attention, hyper_inject, hyper_mix, int8_block_k, linear,
    linear_attention, nvfp4_route_apply, nvfp4_route_plan, packed_moe, ple,
)
from flagmega.importer.qwen4_moe.ple_staging import packed_ple_row_bytes
from flagmega.importer.source import attach_import_source_locations
from flagmega.ir import DType, F, Module, TupleType, effect, tensor_type, verify_module
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from flagmega.ir.ops.nn.recurrent._gdn_state import GatedDeltaNetStateConfig
from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import nvfp4_weight_types
from flagmega.ir.ops.nn.quantized.pack_q6_k_weight import q6_k_weight_type
from flagmega.ir.ops.nn.attention._paged_attention_state import PagedAttentionStateConfig



def _pack_projection(name, value_type, *, int8_only):
    return (value_type.rank == 2 and value_type.dtype == DType.BFLOAT16
            and name.endswith(".weight") and name not in {
                "mlp.gate.weight", "mlp.shared_expert_gate.weight",
            } and (int8_only or name not in {"linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"}))


NVFP4_DENSE_POLICIES = ("outputs", "attention", "attention_hc", "attention_hc_all", "all")
_INT8_ATTENTION_GROUPS = {
    "linear_attention": ("linear_attn.in_proj_qkvz.weight", (
        "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
    )),
    "full_attention": ("self_attn.qkv_index_proj.weight", (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.indexer.index_qk_proj.weight",
    )),
}
_INT8_SHARED_GROUP = ("mlp.shared_expert.gate_up_proj.weight", (
    "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
))
_INT8_QKVZBA_GROUP = ("linear_attn.in_proj_qkvzba.weight", (
    *_INT8_ATTENTION_GROUPS["linear_attention"][1],
    "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
))
_DENSE_Q6_K_PROJECTIONS = frozenset((
    "linear_attn.out_proj.weight", "self_attn.o_proj.weight",
    _INT8_QKVZBA_GROUP[0], *_INT8_QKVZBA_GROUP[1],
    _INT8_ATTENTION_GROUPS["full_attention"][0], *_INT8_ATTENTION_GROUPS["full_attention"][1],
))
# The SM120 decode state uses 160 MiB for GDN and both paged caches.
# Leave another 64 MiB for the CUDA modules, allocator and output buffers.
_HYBRID_Q6K_DECODE_RESERVE_MIB = 224
NUMERICAL_ACCEPTANCE = {
    "policy": "exact_or_spec_tolerance",
    "artifact_verify_required": True,
    "baseline_artifact": ".local/artifacts/baseline",
    "baseline_manifest_sha256": "5f238cb303e81fba528ad023b933e55ead093f3687fd6c5d25954692216fcb5f",
    "perplexity": {
        "protocol": "teacher-forced next-token cross-entropy",
        "prompt_lengths": [32, 128, 1024],
        "target_tokens": 1181,
        "max_aggregate_rel_increase": 0.01,
        "max_prompt_rel_increase": 0.02,
    },
    "first_token_greedy_agreement": {"prompt_lengths": [32, 128, 1024, 2048], "required_matches": 4},
    "wave1_first_token_logits": {
        # The hybrid Q6_K/Q8 profile packs dense projections in Q6_K, HC weights in block-32 hc8,
        # and PLE, token embeddings, and lm_head in block-32 Q8_0. Across all 248,320 logits, it
        # achieves >=0.95 FP32 cosine with exact top-1 agreement and +0.11% aggregate PPL delta
        # versus the pinned BF16-dense/FP8-PLE baseline.
        "prompt_length": 128,
        "reference_precision": "bf16_dense_fp8_ple_bf16_embed",
        "min_fp32_cosine": 0.95,
        "top1_agreement_required": True,
        "required_when_present": True,
    },
    "eager_vs_two_phase_graph": {"prompt_length": 128, "exact_token_ids": 64},
    "finite_fp32_self_argmax": {"prompt_lengths": [32, 128, 1024, 2048], "steps": 3484},
    "cross_engine_trajectory": (
        "Different engines use batched prefill or host-side execution for cold experts, whereas FlagMega "
        "uses sequential decode-1 prefill and GPU Triton-TLE for mapped cold experts. Rounding and "
        "accumulation differences can change a near-tied argmax, and each subsequent greedy step "
        "conditions on that choice. First-token agreement and logit cosine use fixed FlagMega references, "
        "and teacher-forced perplexity measures next-token likelihood on identical inputs. "
        "See docs/concepts/numerical-contracts.md#what-to-compare."
    ),
}
_HYBRID_QKV_GROUP = ("self_attn.qkv_proj.weight", _INT8_ATTENTION_GROUPS["full_attention"][1][:-1])
_HYBRID_BA_GROUP = ("linear_attn.in_proj_ba.weight", _INT8_QKVZBA_GROUP[1][-2:])
_HYBRID_Q6_K_PROJECTIONS = frozenset((
    "linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight",
    _INT8_ATTENTION_GROUPS["linear_attention"][0], *_INT8_ATTENTION_GROUPS["linear_attention"][1],
    _HYBRID_QKV_GROUP[0], *_HYBRID_QKV_GROUP[1],
    _INT8_SHARED_GROUP[0], *_INT8_SHARED_GROUP[1],
))
_HYBRID_BF16_PROJECTIONS = frozenset((
    "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "self_attn.indexer.index_qk_proj.weight",
    "ple.key_proj.weight", "ple.value_proj.weight", "mlp.shared_expert_gate.weight", _HYBRID_BA_GROUP[0],
))
_INT8_HC_GROUPS = tuple(
    (f"{site}.input_mix_weight_down_inject.weight", (
        f"{site}.input_mix_weight_down.weight", f"{site}.block_inject_weight.weight",
    ))
    for site in ("attn_hyper_connection", "mlp_hyper_connection")
)


class Qwen4MoeImporter:

    int8_scale_dtype = "float32"
    hybrid_q6k_q8 = False
    pack_dense_q6_k = False

    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16, use_hc_pre=False):
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.gguf = self.checkpoint.config.get("gguf")
        modelopt = not self.gguf and bool(quantized_layers(self.checkpoint))
        self.config = c = Qwen4MoeConfig.parse(self.checkpoint.config, modelopt=modelopt)
        if modelopt:
            num_blocks = max(num_blocks, (2048 + 64 + block_size - 1) // block_size)
        self.activation_dtype = DType.FLOAT32 if self.gguf else DType.BFLOAT16
        if layer is not None and (type(layer) is not int or not 0 <= layer < c.num_hidden_layers):
            raise ImporterError("Qwen4 requested layer is out of range.")
        self.layers = tuple(range(c.num_hidden_layers)) if layer is None else (layer,)
        self.ple_layers = tuple(layer for layer in self.layers if layer + 1 in c.ple_layer_ids)
        if type(use_hc_pre) is not bool:
            raise ImporterError("Qwen4 use_hc_pre must be a boolean.")
        if use_hc_pre and self.gguf:
            raise ImporterError("Qwen4 packed GGUF HC uses native linear projections.")
        self.use_hc_pre = use_hc_pre
        self.revision = revision
        prefixes = [prefix for prefix in ("model.language_model.", "model.")
                    if prefix + "embed_tokens.weight" in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError("Qwen4 checkpoint must provide one unambiguous text prefix.")
        self.model_prefix = prefixes[0]
        self.expert_bank = None
        self.extra_resident_experts = ()
        self.hybrid_q6k_q8 = os.environ.get("FLAGMEGA_QWEN4_HYBRID_Q6K_Q8") == "1"
        if self.hybrid_q6k_q8 and not modelopt:
            raise ImporterError("The hybrid Q6_K/Q8 profile requires a native ModelOpt NVFP4 checkpoint.")
        self.pack_dense = False
        self.pack_nvfp4 = False
        self.fuse_int8_projections = False
        self.int8_fp32_streams = False
        self.lm_head_encoding = "INT8"
        self.nvfp4_dense_policy = "all"
        self.host_token_embedding = None
        if modelopt and validate_quantization(self.checkpoint, c, self.model_prefix):
            if layer is not None:
                raise ImporterError("Qwen4 ModelOpt expert bank requires a full-model import.")
            self.pack_nvfp4 = os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_NVFP4") == "1"
            if self.pack_nvfp4:
                self.nvfp4_dense_policy = os.environ.get("FLAGMEGA_QWEN4_NVFP4_DENSE_POLICY", "outputs")
                if self.nvfp4_dense_policy not in NVFP4_DENSE_POLICIES:
                    raise ImporterError(f"FLAGMEGA_QWEN4_NVFP4_DENSE_POLICY must be one of {NVFP4_DENSE_POLICIES}.")
                self.lm_head_encoding = os.environ.get("FLAGMEGA_QWEN4_LM_HEAD_ENCODING", "INT8")
                if self.lm_head_encoding not in {"INT8", "NVFP4", "Q6_K"}:
                    raise ImporterError("FLAGMEGA_QWEN4_LM_HEAD_ENCODING must be INT8, NVFP4, or Q6_K.")
            self.pack_dense = self.pack_nvfp4 or os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_INT8") == "1"
            if self.pack_dense:
                self.fuse_int8_projections = (not self.pack_nvfp4
                                             and os.environ.get("FLAGMEGA_QWEN4_FUSE_INT8_PROJECTIONS") == "1")
                self.int8_scale_dtype = os.environ.get("FLAGMEGA_QWEN4_INT8_SCALE_DTYPE", "float32")
                if self.int8_scale_dtype not in {"float32", "float16"}:
                    raise ImporterError("FLAGMEGA_QWEN4_INT8_SCALE_DTYPE must be float32 or float16.")
                self.int8_fp32_streams = (
                    not self.pack_nvfp4 and os.environ.get("FLAGMEGA_QWEN4_INT8_FP32_STREAMS") == "1"
                )
                if self.int8_fp32_streams:
                    self.activation_dtype = DType.FLOAT32
                    self.int8_scale_dtype = "float16"
                if use_hc_pre:
                    raise ImporterError("Packed Qwen4 projections require primitive HC lowering.")
                key = self.model_prefix + "embed_tokens.weight"
                info = self.checkpoint.tensor_info(key)
                source = self.checkpoint.tensor_byte_range(key)
                shape = (c.vocab_size, c.hidden_size)
                if (info.dtype != DType.BFLOAT16 or info.shape != shape or source is None
                        or source.nbytes != prod(shape) * DType.BFLOAT16.itemsize):
                    raise ImporterError(f"Host token embedding requires a contiguous BF16 checkpoint tensor {key!r}.")
                self.host_token_embedding = {"key": key, "padding_idx": c.padding_idx, "width": c.hidden_size}
            if self.hybrid_q6k_q8 and not self.int8_fp32_streams:
                raise ImporterError("The hybrid Q6_K/Q8 profile requires the packed INT8 FP32 streams profile.")
            self.pack_dense_q6_k = (
                self.hybrid_q6k_q8 or os.environ.get("FLAGMEGA_QWEN4_PACK_DENSE_Q6_K") == "1"
            )
            if self.pack_dense_q6_k and not self.int8_fp32_streams:
                raise ImporterError("Dense Q6_K requires the packed INT8 FP32 streams profile.")
            self.expert_bank = self.modelopt_expert_bank()
        self.counts = counts = Counter(c.layer_types[layer] for layer in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(max(1, counts["linear_attention"]), c.num_key_heads,
                                                  c.num_value_heads, c.key_head_dim, c.value_head_dim,
                                                  c.conv_kernel_size, c.hidden_size,
                                                  activation_dtype=self.activation_dtype)
        self.paged_config = PagedAttentionStateConfig(max(1, counts["full_attention"]), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks,
                                                      cache_dtype=DType.FLOAT16 if self.gguf else DType.BFLOAT16)
        self.index_config = PagedAttentionStateConfig(self.paged_config.num_layers, 1, c.indexer_head_dim,
                                                      block_size=block_size, num_blocks=num_blocks)

    def nvfp4_projection(self, name, value_type):
        if not self.pack_nvfp4:
            return False
        n, k = (dim.fixed_value for dim in value_type.shape)
        if k % 32 or n * k < 262144:
            return False
        if name == "lm_head.weight":
            return self.lm_head_encoding == "NVFP4"
        policy = self.nvfp4_dense_policy
        if policy == "all" or name.startswith("mlp.shared_expert."):
            return True
        if name.startswith(("linear_attn.", "self_attn.")):
            return policy != "outputs" or name in {"linear_attn.out_proj.weight", "self_attn.o_proj.weight"}
        if policy in {"attention_hc", "attention_hc_all"} and name.endswith(
                (".input_mix_weight_down.weight", ".block_inject_weight.weight")):
            return True
        return policy == "attention_hc_all" and name.endswith(".input_mix_weight_up.weight")

    def pack_projection(self, name, value_type):
        return (self.pack_dense and (not self.hybrid_q6k_q8 or name not in _HYBRID_BF16_PROJECTIONS)
                and _pack_projection(name, value_type, int8_only=not self.pack_nvfp4))

    def q6_k_projection(self, name):
        if self.hybrid_q6k_q8:
            return name in _HYBRID_Q6_K_PROJECTIONS
        return ((self.pack_dense_q6_k and name in _DENSE_Q6_K_PROJECTIONS)
                or (name == "lm_head.weight" and self.lm_head_encoding == "Q6_K"))

    def projection_storage(self, name, value_type):
        if self.q6_k_projection(name):
            return (q6_k_weight_type(value_type),)
        if self.nvfp4_projection(name, value_type):
            return nvfp4_weight_types(value_type)
        n, k = (dim.fixed_value for dim in value_type.shape)
        block_k = 32 if self.hybrid_q6k_q8 else INT8_BLOCK_K
        return tensor_type("uint8", (n, k)), tensor_type(self.int8_scale_dtype, (n, -(-k // block_k)))

    def int8_projection_groups(self, kind):
        if self.hybrid_q6k_q8:
            attention = _INT8_ATTENTION_GROUPS[kind] if kind == "linear_attention" else _HYBRID_QKV_GROUP
            gates = (_HYBRID_BA_GROUP,) if kind == "linear_attention" else ()
            return (attention, *gates, _INT8_SHARED_GROUP, *_INT8_HC_GROUPS)
        if self.int8_fp32_streams:
            attention = _INT8_QKVZBA_GROUP if kind == "linear_attention" else _INT8_ATTENTION_GROUPS[kind]
            return (attention, _INT8_SHARED_GROUP, *_INT8_HC_GROUPS)
        return (_INT8_ATTENTION_GROUPS[kind], _INT8_SHARED_GROUP) if self.fuse_int8_projections else ()

    def modelopt_expert_bank(self):
        c = self.config
        geometry = dict(num_layers=c.num_hidden_layers, num_experts=c.num_experts,
                        top_k=c.num_experts_per_tok, hidden_dim=c.hidden_size, intermediate_dim=c.intermediate_size)
        layout = NVFP4ExpertLayout(**geometry, resident_count=0)
        keys = frozenset(self.checkpoint.keys)
        for layer in self.layers:
            for expert in range(c.num_experts):
                expert_ranges(self.checkpoint, self.model_prefix, layer, expert, layout.projection_shapes, keys)
        dense_types = [(name, weight) for layer in self.layers
                       for name, weight in c.weight_types(c.layer_types[layer]).items()
                       if not name.startswith("mlp.experts.")]
        dense_types.extend((name, weight) for _ in self.ple_layers for name, weight in c.ple_types().items())
        dense_types.extend(c.hc_types("hyper_connection_mixer", inject=False).items())
        head_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
        dense_types.append(("lm_head.weight", head_type))
        if not self.host_token_embedding and not c.tie_word_embeddings:
            dense_types.append(("embed_tokens.weight", head_type))
        storage_types = [storage_type for name, weight in dense_types
                         for storage_type in (self.projection_storage(name, weight)
                                              if self.pack_projection(name, weight)
                                              else (weight,))]
        dense_bytes = sum(weight.dtype.itemsize * prod(dim.fixed_value for dim in weight.shape)
                          for weight in storage_types)
        try:
            budget_mib = int(os.environ.get("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB", "12288"))
            if budget_mib <= 0:
                raise ValueError
        except ValueError as error:
            raise ImporterError("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB must be a positive integer.") from error
        reserve_mib = _HYBRID_Q6K_DECODE_RESERVE_MIB if self.hybrid_q6k_q8 else 0
        available = max(0, ((budget_mib - reserve_mib) << 20) - dense_bytes - layout.top_k * layout.slot_bytes)
        count = min(layout.num_layers * layout.num_experts, available // layout.slot_bytes)
        profile = os.environ.get("FLAGMEGA_QWEN4_EXPERT_PROFILE")
        if profile:
            packed_count_text = os.environ.get("FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT")
            packed_count = count
            if packed_count_text is not None:
                try:
                    packed_count = int(packed_count_text)
                    if not 0 < packed_count <= count:
                        raise ValueError
                except ValueError as error:
                    raise ImporterError("Packed expert count must fit within the weight budget.") from error
            resident_ids = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, packed_count)
            if packed_count < count:
                full = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, count)
                self.extra_resident_experts = tuple(
                    tuple(sorted(set(desired).difference(packed))) for packed, desired in zip(resident_ids, full, strict=True)
                )
            bank = nvfp4_bank(NVFP4ExpertLayout(**geometry, resident_count=None, resident_ids=resident_ids))
            expected_layout = os.environ.get("FLAGMEGA_QWEN4_PACKED_EXPERT_LAYOUT_SHA256")
            if expected_layout is not None and expected_layout != bank.manifest_sha256:
                raise ImporterError("Expert snapshot placement differs from the requested ranked layout.")
            return bank
        return nvfp4_bank(NVFP4ExpertLayout(**geometry, resident_count=count // layout.num_layers))

    def gguf_layer_types(self, kind, prefix):
        c = self.config
        types = c.weight_types(kind)
        del types["mlp.experts.gate_up_proj"]
        for part in ("gate", "up"):
            types[f"mlp.experts.{part}_proj"] = tensor_type(
                "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
        if kind == "full_attention":
            del types["self_attn.indexer.index_qk_proj.weight"]
            types["self_attn.indexer.q_proj.weight"] = tensor_type(
                "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size))
            types["self_attn.indexer.k_proj.weight"] = tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size))
        elif prefix + "linear_attn.in_proj_qkvz.weight" in self.checkpoint.keys:
            del types["linear_attn.in_proj_qkv.weight"], types["linear_attn.in_proj_z.weight"]
            types["linear_attn.in_proj_qkvz.weight"] = tensor_type("bfloat16", (c.conv_dim + c.value_dim, c.hidden_size))
        for block in ("attn", "mlp"):
            stem = f"{block}_hyper_connection."
            combined = stem + "input_mix_weight_down_inject.weight"
            if prefix + combined in self.checkpoint.keys:
                del types[stem + "input_mix_weight_down.weight"], types[stem + "block_inject_weight.weight"]
                types[combined] = tensor_type("bfloat16", (c.hc_lowrank + c.hc_count, c.hc_width))
        shexp_gate = "mlp.shared_expert_gate.weight"
        if prefix + shexp_gate in self.checkpoint.keys:
            if self.checkpoint.tensor_info(prefix + shexp_gate).shape == (c.hidden_size,):
                types[shexp_gate] = tensor_type("float32", (c.hidden_size,))
        return types

    def import_module(self):
        importer = self
        c = self.config

        class Graph(Module):

            def weight_abi(self, key, value_type):
                info = importer.checkpoint.tensor_info(key)
                shape = tuple(dim.fixed_value for dim in value_type.shape)
                if info.shape != shape or (not importer.gguf and info.dtype != value_type.dtype):
                    raise ImporterError(f"Qwen4 tensor {key!r} requires {value_type.dtype.value}{shape}; "
                                        f"got {info.dtype.value}{info.shape}.")
                encoding = info.quant_type
                if encoding is not None:
                    if encoding not in BLOCK_BYTES or info.physical_shape is None:
                        raise ImporterError(f"Qwen4 tensor {key!r} has unsupported packed storage {encoding}.")
                    value_type = tensor_type(DType.UINT8, info.physical_shape)
                else:
                    value_type = tensor_type(info.dtype, info.shape)
                return value_type, encoding

            def weight_at(self, key, value_type, *, group=None, fp32_gemv=False):
                value_type, encoding = self.weight_abi(key, value_type)
                info = importer.checkpoint.tensor_info(key)
                metadata = {} if group is None else {"rdata_group": group}
                if encoding is not None:
                    metadata["gguf_encoding"] = encoding
                if fp32_gemv:
                    metadata["bf16_weight_fp32_gemv"] = True
                return self.weight(key, value_type, key=key, source=info.source, id="w_" + key.replace(".", "_"),
                                   metadata=metadata)

            def projection_at(self, key, value_type, *, name, group=None):
                if not importer.pack_projection(name, value_type):
                    return self.weight_at(key, value_type, group=group, fp32_gemv=(
                        importer.hybrid_q6k_q8 and name in _HYBRID_BF16_PROJECTIONS
                    ))
                source = self.weight_at(key, value_type)
                if importer.q6_k_projection(name):
                    metadata = {"gguf_encoding": "Q6_K"}
                    if group is not None:
                        metadata["rdata_group"] = group
                    return F.nn.pack_q6_k_weight(source, name=f"{key}.q6_k",
                                                 metadata=metadata)
                if importer.nvfp4_projection(name, value_type):
                    packed = F.nn.pack_nvfp4_weight(source)
                else:
                    head = name == "lm_head.weight"
                    rounding = "default"
                    if importer.hybrid_q6k_q8:
                        rounding = "ggml_q8_0" if head else "hc8"
                    packed = F.nn.pack_int8_weight(
                        source, block_k=32 if importer.hybrid_q6k_q8 else INT8_BLOCK_K,
                        scale_dtype=importer.int8_scale_dtype, rounding=rounding, bit_planes=screen_head and head)
                fields = []
                for i, component in enumerate(("codes", "scales")):
                    metadata = None if group is None else {"rdata_group": {
                        **group, "name": f"{group['name']}.{component}",
                    }}
                    fields.append(F.tensors.get_item(packed, i, name=f"{key}.{component}", metadata=metadata))
                return tuple(fields)

            def decoder(self, kind, rotary_type, *, native_types=None, suffix=""):
                is_linear = kind == "linear_attention"
                name = ("decode_linear" if is_linear else "decode_qsa") + suffix
                params = []

                def parameter(key, type_, encoding=None):
                    metadata = {"function_parameter": name}
                    if importer.hybrid_q6k_q8 and key in _HYBRID_BF16_PROJECTIONS:
                        metadata["bf16_weight_fp32_gemv"] = True
                    if encoding is not None:
                        metadata["gguf_encoding"] = encoding
                    node = self.input(key, type_, id=f"{name}_{key.replace('.', '_')}",
                                      metadata=metadata)
                    params.append(node)
                    return node

                streams = parameter("streams", tensor_type(importer.activation_dtype, (1, c.hc_width)))
                state = parameter("state", importer.gdn_config.ref_type if is_linear else importer.paged_config.ref_type)
                layer_id = parameter("layer_id", tensor_type("int32", ()))
                if not is_linear:
                    index = parameter("index_state", importer.index_config.ref_type)
                    advance = parameter("advance", tensor_type("bool", ()))
                    cos, sin = (parameter(key, rotary_type) for key in ("cos", "sin"))
                types = c.weight_types(kind)
                if importer.expert_bank:
                    types = {key: type_ for key, type_ in types.items()
                             if not key.startswith("mlp.experts.") and key != "mlp.gate.weight"
                             and not (importer.int8_fp32_streams and key.startswith("mlp.shared_expert"))}
                else:
                    del types["mlp.experts.gate_up_proj"]
                    for part in ("gate", "up"):
                        types[f"mlp.experts.{part}_proj"] = tensor_type(
                            "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
                if not is_linear and not importer.pack_dense:
                    del types["self_attn.indexer.index_qk_proj.weight"]
                    types.update({
                        "self_attn.q_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                        "self_attn.gate_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                        "self_attn.indexer.q_proj.weight": tensor_type(
                            "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size)),
                        "self_attn.indexer.k_proj.weight": tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size)),
                    })
                if native_types is not None:
                    types = native_types
                    weights = {key: parameter(key, type_, encoding) for key, (type_, encoding) in types.items()}
                else:
                    for key, members in importer.int8_projection_groups(kind):
                        if importer.int8_fp32_streams and key.startswith("mlp.shared_expert"):
                            continue
                        fields = tuple(types.pop(member) for member in members)
                        rows = sum(field.shape[0].fixed_value for field in fields)
                        types[key] = tensor_type(fields[0].dtype, (rows, fields[0].shape[1]))
                    weights = {}
                    for key, type_ in types.items():
                        if not importer.pack_projection(key, type_):
                            weights[key] = parameter(key, type_)
                            continue
                        storage = importer.projection_storage(key, type_)
                        if importer.q6_k_projection(key):
                            packed, = storage
                            weights[key] = parameter(f"{key}.q6_k", packed, "Q6_K")
                        else:
                            weights[key] = tuple(
                                parameter(f"{key}.{suffix}", storage_type)
                                for suffix, storage_type in zip(("codes", "scales"), storage, strict=True)
                            )
                mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="attn_hyper_connection",
                                             name=f"{name}_attn_hc", use_hc_pre=importer.use_hc_pre)
                if is_linear:
                    output = linear_attention(mixed, state, layer_id, weights, c, prefix=name,
                                              packed_projection_q8_1=bool(importer.gguf),
                                              value_head_order=(importer.gguf or {}).get("value_head_order", "grouped"))
                    states = (state,)
                else:
                    output, state, index = full_attention(mixed, state, index, layer_id, advance, cos, sin,
                                                         weights, c, prefix=name,
                                                         cache_dtype=importer.paged_config.cache_dtype,
                                                         contiguous_query_gate=importer.int8_fp32_streams,
                                                         bf16_norm_boundaries=bf16_qsa_norms)
                    states = (state, index)
                streams = hyper_inject(streams, output, injection, c)
                mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="mlp_hyper_connection",
                                             name=f"{name}_mlp_hc", use_hc_pre=importer.use_hc_pre)
                if importer.int8_fp32_streams:
                    results = (streams, mixed, injection, *states)
                elif importer.expert_bank:
                    shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
                    shared = dense_shared_expert(mixed, weights, shared_gate, prefix=name)
                    results = (streams, mixed, injection, shared, *states)
                else:
                    if native_types is not None:
                        mlp = packed_moe(mixed, weights, c, prefix=name)
                    else:
                        mlp = build_moe(mixed, weights, c, prefix=name, build_shared_expert=dense_shared_expert,
                                        router_output_dtype="float32")
                    results = (hyper_inject(streams, mlp, injection, c), *states)
                self.function(name, params, results,
                              attrs={"calling_convention": "device", "noinline": True, "reusable": True})
                return name, tuple(types), tuple(result.type for result in results)

            def forward(self):
                ids = self.input("input_ids", tensor_type("int32", (1,)), id="input_ids")
                gdn = self.input("gated_delta_net_state", importer.gdn_config.ref_type, id="gdn_state")
                paged = self.input("paged_attention_state", importer.paged_config.ref_type, id="paged_state")
                index = self.input("qsa_index_state", importer.index_config.ref_type, id="qsa_index_state")
                params = [ids, gdn, paged, index]
                prefix = importer.model_prefix
                ple_inputs = {}
                for layer in importer.ple_layers:
                    rows_type = tensor_type("bfloat16", (1, c.ple_embed_dim))
                    encoding = None
                    if importer.gguf:
                        key = f"{prefix}layers.{layer}.ple.ple_embedding.weight"
                        info = importer.checkpoint.tensor_info(key)
                        row_bytes = packed_ple_row_bytes(info, c.ple_embed_dim // c.ngram_heads)
                        rows_type = tensor_type("uint8", (c.ngram_heads, row_bytes))
                        encoding = info.quant_type
                    rows = self.input(f"ple_rows_{layer}", rows_type, id=f"ple_rows_{layer}")
                    history = self.input(f"ple_history_{layer}", tensor_type(importer.activation_dtype, (c.ple_history, c.hc_width)),
                                         id=f"ple_history_{layer}")
                    ple_inputs[layer] = rows, history, encoding
                    params.extend((rows, history))

                if importer.host_token_embedding:
                    hidden = self.input("token_embedding_row", tensor_type("bfloat16", (1, c.hidden_size)),
                                        id="token_embedding_row")
                    params.append(hidden)

                roots = {}
                if importer.expert_bank:
                    for name, root in importer.expert_bank.roots.items():
                        if name != "stage_base":
                            roots[name] = self.input(name, tensor_type(root.dtype, root.shape), id=name)
                    params.extend(roots.values())

                embedding_key = prefix + "embed_tokens.weight"
                embedding_type = tensor_type("bfloat16", (c.vocab_size, c.hidden_size))
                if not importer.host_token_embedding:
                    embedding = self.weight_at(embedding_key, embedding_type)
                    hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, name="token_embedding",
                                            weight_encoding=embedding.metadata.get("gguf_encoding"),
                                            output_data_type=(importer.activation_dtype
                                                              if embedding.metadata.get("gguf_encoding") else None))
                streams = F.tensors.reshape(
                    F.tensors.broadcast_to(F.tensors.reshape(hidden, (1, 1, c.hidden_size)),
                                           shape=(1, c.hc_count, c.hidden_size),
                                           output_dtype=DType.FLOAT32 if importer.int8_fp32_streams else None),
                    (1, c.hc_width), name="initial_streams")
                cos, sin = None, None
                if importer.counts["full_attention"]:
                    cos, sin = F.tensors.get_items(
                        F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                              name="position_embeddings"), 0, 1, name_prefix="main_rotary")
                rotary = cos.type if cos is not None else None
                decoders = {} if importer.gguf else {kind: self.decoder(kind, rotary) for kind in importer.counts}
                next_history = []
                indices = Counter()
                for layer in importer.layers:
                    kind = c.layer_types[layer]
                    layer_prefix = f"{prefix}layers.{layer}."
                    if layer in ple_inputs:
                        rows, history, encoding = ple_inputs[layer]
                        if encoding is not None:
                            head_ids = [F.builtin.splat_const(tensor_type("int32", (1,)), i)
                                        for i in range(c.ngram_heads)]
                            head_ids = head_ids[0] if len(head_ids) == 1 else F.tensors.concat(*head_ids, axis=0)
                            rows = F.tensors.reshape(F.nn.embedding(head_ids, rows, weight_encoding=encoding,
                                                                                 output_data_type=importer.activation_dtype),
                                                     (1, c.ple_embed_dim))
                        weights = {key: self.projection_at(layer_prefix + key, type_, name=key)
                                   for key, type_ in c.ple_types().items()}
                        streams, history = ple(streams, rows, history, weights, c, prefix=f"layer_{layer}_ple")
                        next_history.append(history)
                    ordinal = indices[kind]
                    indices[kind] += 1
                    layer_id = F.builtin.scalar_const(tensor_type("int32", ()), ordinal, name=f"layer_{layer}_state_id")
                    is_linear = kind == "linear_attention"
                    states = (gdn,) if is_linear else (paged, index)
                    args = [streams, states[0], layer_id]
                    if not is_linear:
                        advance = F.builtin.scalar_const(tensor_type("bool", ()),
                                                         indices[kind] == importer.counts[kind])
                        args.extend((index, advance, cos, sin))
                    if importer.gguf:
                        layout = importer.gguf_layer_types(kind, layer_prefix)
                        native = {key: self.weight_abi(layer_prefix + key, type_) for key, type_ in layout.items()}
                        signature = (kind, tuple(native.items()))
                        if signature not in decoders:
                            decoders[signature] = self.decoder(kind, rotary, native_types=native,
                                                               suffix=f"_gguf_{layer}")
                        decoder, weight_keys, result_types = decoders[signature]
                        weights = {key: self.weight_at(layer_prefix + key, type_) for key, type_ in layout.items()}
                    else:
                        decoder, weight_keys, result_types = decoders[kind]
                        weights = self.dense_layer_weights(kind, layer_prefix, ordinal, layer)
                    for key in weight_keys:
                        weight = weights[key]
                        args.extend(weight if isinstance(weight, tuple) else (weight,))
                    resource = "gated_delta_net_state" if is_linear else "paged_attention_kv_cache"
                    call = F.builtin.call(*args, callee=decoder, result_type=TupleType(result_types),
                                          effect=effect("read_write", resource), name=f"layer_{layer}_call",
                                          metadata={"layer_index": layer, "state_layer_index": ordinal})
                    fields = F.tensors.get_items(call, *range(len(result_types)), name_prefix=f"layer_{layer}")
                    if importer.expert_bank:
                        streams, mixed, injection, *rest = fields
                        router = weights["mlp.gate.weight"]
                        if importer.int8_fp32_streams:
                            states = rest
                            shared_gate = F.math.sigmoid(linear(mixed, weights["mlp.shared_expert_gate.weight"]))
                            shared = dense_shared_expert(mixed, weights, shared_gate, prefix=f"layer_{layer}")
                        else:
                            shared, *states = rest
                        route_plan = nvfp4_route_plan(mixed, router, c, importer.expert_bank, roots, layer,
                                                      fp32_router=importer.int8_fp32_streams)
                        routed = nvfp4_route_apply(mixed, route_plan, importer.expert_bank.nvfp4, layer,
                                                   preactivated=preactivate_experts)
                        routed = F.tensors.cast(routed, shared.type.dtype)
                        if importer.hybrid_q6k_q8:
                            # Visit the shared branch before the routed projections so gather can overlap it.
                            mlp = F.math.add(shared, routed)
                        else:
                            mlp = F.math.add(routed, shared)
                        streams = hyper_inject(streams, mlp, injection, c)
                    else:
                        streams, *states = fields
                    if is_linear:
                        gdn, = states
                    else:
                        paged, index = states

                mixer = {key: self.projection_at(prefix + key, type_, name=key)
                         for key, type_ in c.hc_types("hyper_connection_mixer", inject=False).items()}
                hidden, _ = hyper_mix(streams, mixer, c, inject=False, prefix="hyper_connection_mixer",
                                      use_hc_pre=importer.use_hc_pre)
                if c.tie_word_embeddings and not importer.host_token_embedding:
                    head = embedding
                else:
                    head_key = embedding_key if c.tie_word_embeddings else "lm_head.weight"
                    head = self.projection_at(head_key, embedding_type, name="lm_head.weight")
                if importer.lm_head_encoding == "Q6_K":
                    hidden = F.tensors.cast(hidden, "float32")
                if screen_head:
                    logits = F.math.block_scaled_matmul(
                        hidden, *head, weight_block_n=1, weight_block_k=int8_block_k(*head),
                        activation_quantization="none", output_data_type="float32", int8_plane_screen=True,
                        name="logits")
                else:
                    logits = linear(hidden, head, output_dtype="float32", name="logits")
                token = F.nn.greedy_sample(logits, name="next_token")
                self.function("main", params, (logits, token, gdn, paged, index, *next_history))

            def dense_layer_weights(self, kind, layer_prefix, ordinal, layer):
                groups = importer.int8_projection_groups(kind)
                fused_members = {member for _, members in groups for member in members}
                weights = {
                    key: self.projection_at(layer_prefix + key, type_, name=key,
                                            group=None if key in fused_members else {
                                                "name": f"decoder.{kind}.{key}", "index": ordinal,
                                                "count": importer.counts[kind],
                                            })
                    for key, type_ in c.weight_types(kind).items()
                    if not importer.expert_bank or not key.startswith("mlp.experts.")
                }
                for key, members in groups:
                    fields = tuple(weights.pop(member) for member in members)
                    if importer.hybrid_q6k_q8 and key == _HYBRID_BA_GROUP[0]:
                        weights[key] = F.tensors.concat(*fields, axis=0, name=layer_prefix + key, metadata={
                            "bf16_weight_fp32_gemv": True,
                            "rdata_group": {"name": f"decoder.{kind}.{key}", "index": ordinal,
                                            "count": importer.counts[kind]},
                        })
                        continue
                    q6_k = importer.q6_k_projection(key)
                    if q6_k:
                        fields = tuple((field,) for field in fields)
                    if importer.int8_fp32_streams and key in ("self_attn.qkv_index_proj.weight", _HYBRID_QKV_GROUP[0]):
                        query_gate, *remaining = fields
                        by_component = []
                        for tensor in query_gate:
                            width = tensor.type.shape[-1].fixed_value
                            grouped = F.tensors.reshape(tensor, (c.num_attention_heads, 2, c.head_dim, width))
                            by_component.append(tuple(
                                F.tensors.reshape(F.tensors.slice(grouped, starts=(i,), ends=(i + 1,), axes=(1,)),
                                                  (c.query_size, width))
                                for i in (0, 1)))
                        fields = (*zip(*by_component, strict=True), *remaining)
                    components = ("q6_k",) if q6_k else ("codes", "scales")
                    packed = tuple(
                        F.tensors.concat(*operands, axis=0, name=f"{layer_prefix}{key}.{component}", metadata={
                            "rdata_group": {"name": f"decoder.{kind}.{key}.{component}", "index": ordinal,
                                            "count": importer.counts[kind]},
                            **({"gguf_encoding": "Q6_K"} if q6_k else {}),
                        })
                        for component, operands in zip(components, zip(*fields, strict=True), strict=True)
                    )
                    weights[key] = packed[0] if q6_k else packed
                if not importer.expert_bank:
                    packed = weights.pop("mlp.experts.gate_up_proj")
                    width = c.intermediate_size
                    for part, start in (("gate", 0), ("up", width)):
                        weights[f"mlp.experts.{part}_proj"] = F.tensors.slice(
                            packed, starts=(start,), ends=(start + width,), axes=(1,),
                            name=f"layer_{layer}_{part}_bank")
                if kind == "full_attention" and not importer.pack_dense:
                    q_gate = F.tensors.reshape(weights["self_attn.q_proj.weight"],
                                               (c.num_attention_heads, 2, c.head_dim, c.hidden_size))
                    for offset, part in enumerate(("q", "gate")):
                        rows = F.tensors.slice(q_gate, starts=(offset,), ends=(offset + 1,), axes=(1,))
                        weights[f"self_attn.{part}_proj.weight"] = F.tensors.reshape(
                            rows, (c.query_size, c.hidden_size))
                    index_qk = weights.pop("self_attn.indexer.index_qk_proj.weight")
                    split = c.indexer_n_heads * c.indexer_head_dim
                    for part, start, end in (("q", 0, split), ("k", split, None)):
                        weights[f"self_attn.indexer.{part}_proj.weight"] = F.tensors.slice(
                            index_qk, starts=(start,), ends=(end,), axes=(0,))
                return weights

        metadata = {
            "architecture": "Qwen4MoeForConditionalGeneration",
            "model_type": "qwen4_moe",
            "mode": "decode-1",
            "execution_phase": "decode",
            "tokens_per_call": 1,
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "qwen4_decode_abi": 1,
            "checkpoint_path": (str(self.checkpoint.path) if self.gguf else
                                str(self.checkpoint.root) if hasattr(self.checkpoint, "root") else None),
            "num_hidden_layers": len(self.layers),
            "source_num_hidden_layers": c.num_hidden_layers,
            "imported_layer_indices": self.layers,
            "layer_types": tuple(c.layer_types[layer] for layer in self.layers),
            "ple_layer_ids": tuple(layer + 1 for layer in self.ple_layers),
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "num_experts": c.num_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "numerical_contract": "qwen4-gguf-decode" if self.gguf else "qwen4-bf16-decode",
        }
        if self.expert_bank is not None:
            metadata.update(expert_bank=self.expert_bank.to_data(), numerical_contract="qwen4-modelopt-nvfp4-decode")
        if self.extra_resident_experts:
            metadata["nvfp4_extra_resident_experts"] = self.extra_resident_experts
        preactivate_experts = self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_PREACTIVATE_NVFP4") == "1"
        bf16_qsa_norms = self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_QSA_BF16_NORMS") == "1"
        overlap_gather = self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_OVERLAP_GATHER") == "1"
        screen_head = self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_SCREEN_INT8_HEAD") == "1"
        if screen_head:
            metadata["int8_head_weight_layout"] = "int8_hi4_mid2_lo2"
        if screen_head and os.environ.get("FLAGMEGA_QWEN4_SM120_DECODE_TUNING") == "1":
            metadata["sm120_decode_tuning"] = "seeded"
        if overlap_gather:
            metadata["sm120_nvfp4_overlap_gather"] = True
            metadata["sm120_nvfp4_overlap_hits"] = True
            if (slots := os.environ.get("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS")) is not None:
                try:
                    slots = int(slots)
                    if not 0 <= slots <= 256:
                        raise ValueError
                except ValueError as error:
                    raise ImporterError("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS must be between 0 and 256.") from error
                metadata["nvfp4_dynamic_slots"] = slots
                profile = os.environ.get("FLAGMEGA_QWEN4_EXPERT_PROFILE")
                if slots and profile and self.expert_bank is not None:
                    layout = self.expert_bank.nvfp4
                    total = sum(len(layout.resident_experts(layer)) for layer in range(layout.num_layers))
                    total += sum(map(len, self.extra_resident_experts or ()))
                    ranked = ranked_resident_experts(profile, layout.num_layers, layout.num_experts, total,
                                                     preserve_rank=True)
                    metadata["nvfp4_cache_victims"] = tuple(layer[-slots:] for layer in ranked)
        if self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_BF16_RESIDUALS") == "1":
            metadata["sm120_bf16_residual_rounding"] = True
        if self.int8_fp32_streams and os.environ.get("FLAGMEGA_QWEN4_INT8_REUSE_ROWS") == "1":
            metadata["sm120_int8_reuse_rows"] = True
        if self.host_token_embedding:
            metadata.update(host_token_embedding=self.host_token_embedding,
                            numerical_contract=("qwen4-modelopt-nvfp4-dense-decode" if self.pack_nvfp4
                                                else "qwen4-modelopt-nvfp4-int8-decode"))
        if self.int8_fp32_streams:
            metadata["fp32_residual_fusions"] = True
        if self.hybrid_q6k_q8:
            metadata["host_table_storage"] = "q8_0"
            metadata["host_q8_decode_reserve_mib"] = _HYBRID_Q6K_DECODE_RESERVE_MIB
            if len(self.layers) == c.num_hidden_layers:
                metadata["numerical_acceptance"] = NUMERICAL_ACCEPTANCE
        if self.pack_dense_q6_k:
            metadata["dense_projection_encoding"] = "Q6_K"
        graph = Graph(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
        return verify_module(attach_import_source_locations(graph, architecture=metadata["architecture"],
                                                            revision=self.revision))
