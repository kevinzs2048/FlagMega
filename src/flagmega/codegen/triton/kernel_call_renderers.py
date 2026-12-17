# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry and compatibility exports for bufferized Triton calls."""

from functools import partial

from flagmega.codegen.triton.families.static_tensor import FAMILIES, NVFP4_FAMILIES
from flagmega.codegen.triton.renderers.quantized.sm120_projection import dense_projection_call, sm120_projection_call
from flagmega.codegen.triton.renderers.tensor.static_tensor import static_tensor_call

from flagmega.codegen.triton.renderers.tensor import (
    broadcast_to_call, concat_call, gather_call, tensor_transform_call, vector_relayout_call,
)
from flagmega.codegen.triton.renderers.recurrent import (
    _gdn_convolution_call, _gdn_fused_q8_call, _gdn_recurrent_call, _ple_gate_call,
    _ple_gated_norm_call, _ple_grouped_gate_call, _ple_short_conv_call,
    delta_rule_block_update_call, delta_rule_chunk_fixup_call, delta_rule_chunk_transfer_call,
    delta_rule_coefficients_call, delta_rule_gates_call, delta_rule_log_prefix_call,
    kda_convolution_call, kda_gated_recurrent_call, kda_input_projection_call, kda_recurrent_call,
)
from flagmega.codegen.triton.renderers.moe import (
    fp32_router_logits_call,
)
from flagmega.codegen.triton.renderers.moe.routed_experts_renderer import routed_experts_call
from flagmega.codegen.triton.renderers.residual import (
    gated_residual_inject_call, hc_pre_collapse_call, hc_pre_down_gate_call, hc_pre_norm_call,
    hyper_inject_call, mhc_post_call, mhc_pre_call,
)
from flagmega.codegen.triton.renderers.matmul.interleaved_projection_renderer import interleaved_projection_call
from flagmega.codegen.triton.renderers.matmul.matmul import (
    _dense_matmul_call, _dense_matmul_glu_call, _dense_matmul_norm_stats_call,
    _k_major_n8_k16_k_contiguity, _qkv_parallel_linear_call,
)
from flagmega.codegen.triton.renderers.matmul.partitioned_linear_renderer import partitioned_linear_call
from flagmega.codegen.triton.renderers.matmul.split_k_dense_glu import split_k_dense_glu_call
from flagmega.codegen.triton.renderers.norm.l2_normalization_renderer import l2_normalization_call
from flagmega.codegen.triton.renderers.norm.norm import (
    _add_norm_stats_call, _canonical_norm_stats_execution_active, _gated_norm_apply_call,
    _gather_reduce_add_norm_apply_call, _gather_reduce_add_norm_stats_call,
    _gather_reduce_norm_apply_call, _norm_apply_call, _norm_stats_call, _rms_norm_call,
    _sm120_norm_q8_call,
)
from flagmega.codegen.triton.renderers.norm.vectorized_add_norm_stats_renderer import vectorized_add_norm_stats_call
from flagmega.codegen.triton.renderers.attention.attention import (
    _cache_update_call, _dsa_indexer_call, _dsa_paged_attention_call, _encode_qkv_rope_with_cache,
    _gather_reduce_qkv_statistics_call, _gqa_decode_attn_call, _ordinary_paged_attention_call,
    _paged_attention_combine_call, _paged_attention_gated_combine_call,
    _paged_attention_partial_call, _qkv_rope_with_cache_call, _qsa_indexer_call,
    _rms_norm_rope_call, _rope_call, _rotary_embedding_call,
)
from flagmega.codegen.triton.renderers.attention.mla_renderer import mla_projection_call
from flagmega.codegen.triton.renderers.quantized.partitioned_block_scaled_linear_renderer import (
    partitioned_block_scaled_linear_call,
)
from flagmega.codegen.triton.renderers.quantized.quantized import (
    _block_fp8_call, _gated_block_fp8_call, _iq4_projection_alignment, _iq4_schedule_context,
    _matmul_glu_call, _q6_k_q8_1_prepare_call, _scaled_accumulation_mode,
)
from flagmega.codegen.triton.renderers.quantized.swiglu_block_scaled_matmul_renderer import (
    swiglu_block_scaled_matmul_call,
)
from flagmega.codegen.triton.renderers.elementwise.elementwise import _elementwise_call, _repack_vector_coordinates
from flagmega.codegen.triton.renderers.elementwise.reduce_sum_renderer import reduce_sum_call
from flagmega.codegen.triton.renderers.elementwise.softmax_renderer import softmax_call
from flagmega.codegen.triton.renderers.elementwise.top_k_renderer import top_k_call
from flagmega.codegen.triton.renderers.common import (
    _MAX_OWNER_LOCAL_ROWS, _access_in_result_domain, _bind_transfer_pipeline_parameters, _buffer,
    _buffers, _call_runtime_arguments, _next_power_of_two, _parameter, _pointer,
    _same_suffix_local_mapping, _scalar_expression, _scalar_last_axis_domain, _scalar_local_domain,
    _static_shape, _triton_dtype, _unflattened_coordinates, _bind_explicit_task_recipe,
    _bind_rendered_operands, _call_metadata, _encoder_arguments, supports_vectorized_q8,
    _FAMILY_ENCODERS, _ascend_encoder_arguments, register_family_encoder,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _boxing_call, _canonical_writer_active, _compact_source_coordinates,
    _cross_chip_partial_source, _distributed_unique_writer_active, _exclusive_participation_active,
    _linear_owner_expression, _mesh_coordinate, _partial_group_owner_expression,
    _partial_group_owner_expression_for_axes, _physical_component_owner,
)
from flagmega.codegen.triton.renderers.embedding import (
    _embedding_call,
)
from flagmega.codegen.triton.renderers.sampling import (
    _greedy_sample_call,
)
from flagmega.codegen.triton.renderers.moe import (
    routed_bank_down_call, routed_bank_gate_up_call, routing_call, sparse_experts_down_call,
    sparse_experts_gate_up_call, sparse_experts_routes_call,
)
from flagmega.errors import CodegenError


_FAMILY_ENCODERS.update(dict.fromkeys(FAMILIES, static_tensor_call))
_FAMILY_ENCODERS.update(dict.fromkeys(NVFP4_FAMILIES, sm120_projection_call))

_FAMILY_ENCODERS.update({
    "dense_projection": dense_projection_call,
    "split_k_dense_glu": split_k_dense_glu_call,
    "delta_rule_coefficients": delta_rule_coefficients_call,
    "delta_rule_log_prefix": delta_rule_log_prefix_call,
    "delta_rule_block_update": delta_rule_block_update_call,
    "delta_rule_chunked_block_update": delta_rule_block_update_call,
    "delta_rule_chunk_transfer": delta_rule_chunk_transfer_call,
    "delta_rule_chunk_fixup": delta_rule_chunk_fixup_call,
    "delta_rule_gates": delta_rule_gates_call,
    "l2_normalization": l2_normalization_call,
    "pack": vector_relayout_call,
    "concat": concat_call,
    "broadcast_to": broadcast_to_call,
    "softmax": softmax_call,
    "reduce_sum": reduce_sum_call,
    "fp32_router_logits": fp32_router_logits_call,
    "routed_bank_gate_up": routed_bank_gate_up_call,
    "routed_bank_down": routed_bank_down_call,
    "routed_experts": routed_experts_call,
    "top_k": top_k_call,
    "staged_routing": routing_call,
    "kda_convolution": kda_convolution_call,
    "kda_recurrent_core": kda_recurrent_call,
    "kda_gated_recurrent_core": kda_gated_recurrent_call,
    "mhc_pre": mhc_pre_call,
    "mhc_post": mhc_post_call,
    "sparse_experts_gate_up": sparse_experts_gate_up_call,
    "sparse_experts_down": sparse_experts_down_call,
    "partitioned_sparse_experts_down": sparse_experts_down_call,
    "sparse_experts_dispatch": sparse_experts_routes_call,
    "sparse_experts_weighted_sum": sparse_experts_routes_call,
    "unpack": vector_relayout_call,
    "pad": tensor_transform_call,
    "slice": tensor_transform_call,
    "gather": gather_call,
    "embedding": _embedding_call,
    "rms_norm": _rms_norm_call,
    "block_fp8": _block_fp8_call,
    "q6_k_q8_1_prepare": _q6_k_q8_1_prepare_call,
    "gated_block_fp8": _gated_block_fp8_call,
    "hc_pre_norm": hc_pre_norm_call,
    "hc_pre_down_gate": hc_pre_down_gate_call,
    "hc_pre_collapse": hc_pre_collapse_call,
    "hyper_inject": hyper_inject_call,
    "swiglu_block_scaled_matmul": swiglu_block_scaled_matmul_call,
    "gated_residual_inject": gated_residual_inject_call,
    "interleaved_projection": interleaved_projection_call,
    "distributed_boxing": _boxing_call,
    "gdn_convolution": _gdn_convolution_call,
    "gdn_recurrent": _gdn_recurrent_call,
    "add_norm_stats": _add_norm_stats_call,
    "add_rms_norm_q8": _sm120_norm_q8_call,
    "norm_apply_q8": _sm120_norm_q8_call,
    "dual_rms_norm_q8": _sm120_norm_q8_call,
    "vectorized_add_norm_stats": vectorized_add_norm_stats_call,
    "gather_reduce_add_norm_stats": _gather_reduce_add_norm_stats_call,
    "gather_reduce_add_norm_apply": _gather_reduce_add_norm_apply_call,
    "gather_reduce_norm_apply": _gather_reduce_norm_apply_call,
    "norm_apply": _norm_apply_call,
    "gated_norm_apply": _gated_norm_apply_call,
    "matmul_glu": _matmul_glu_call,
    "elementwise": _elementwise_call,
    "norm_stats": _norm_stats_call,
    "dense_matmul": _dense_matmul_call,
    "dense_matmul_glu": _dense_matmul_glu_call,
    "qkv_parallel_linear": _qkv_parallel_linear_call,
    "qkv_rope_with_cache": _qkv_rope_with_cache_call,
    "gather_reduce_qkv_rope_with_cache": _gather_reduce_qkv_statistics_call,
    "rotary_embedding": _rotary_embedding_call,
    "rope": _rope_call,
    "update_paged_attention_kv_cache": _cache_update_call,
    "update_paged_attention_kv_cache_pair": _cache_update_call,
    "gdn_fused_q8": _gdn_fused_q8_call,
    "gqa_decode_attn": _gqa_decode_attn_call,
    "paged_attention_split": _ordinary_paged_attention_call,
    "paged_attention_partial": _paged_attention_partial_call,
    "paged_attention_combine": _paged_attention_combine_call,
    "paged_attention_gated_combine": _paged_attention_gated_combine_call,
    "qsa_indexer": _qsa_indexer_call,
    "ple_gate": _ple_gate_call,
    "ple_short_conv": _ple_short_conv_call,
    "ple_grouped_gate": _ple_grouped_gate_call,
    "ple_gated_norm": _ple_gated_norm_call,
    "dsa_indexer": _dsa_indexer_call,
    "dsa_paged_attention": _dsa_paged_attention_call,
    "rms_norm_rope": _rms_norm_rope_call,
    "mla_projection": mla_projection_call,
    "kda_input_projection": kda_input_projection_call,
    "partitioned_linear": partitioned_linear_call,
    "partitioned_block_scaled_linear": partitioned_block_scaled_linear_call,
    "greedy_sample": _greedy_sample_call,
})


def prepare_kernel_calls(
    raw_calls,
    *,
    function_name: str,
    readonly_device_views=None,
    owned_pool_origins=None,
    platform=None,
) -> list[dict[str, object]]:
    """Lower bufferized PrimFunction calls to structured template operands."""

    calls: list[dict[str, object]] = []
    for ordinal, raw in enumerate(raw_calls):
        call = _call_metadata(raw, function_name, ordinal)
        family = call["family"]
        if family in {"q8_1_prepare", "iq4_q8_projection", "iq4_q8_glu", "iq4_q8_interleaved"}:
            from flagmega.codegen.triton.renderers.quantized.iq4_q8_dispatch import register
            register()
        if family.startswith("routed_experts_"):
            from flagmega.codegen.triton.renderers.moe.routed import register
            register()
        encoder = _FAMILY_ENCODERS.get(family)
        if encoder is None and family in {
            "iq4_streaming_projection", "iq4_streaming_glu", "iq4_streaming_interleaved"
        }:
            from flagmega.codegen.triton.renderers.quantized.iq4_streaming_renderer import encode_default
            encoder = partial(encode_default, interleaved_call=interleaved_projection_call)
        if encoder is None:
            raise CodegenError(f"TIR call {call['call']!r} has no renderer for {family}/{call['variant']}.")
        encoder_raw = _encoder_arguments(raw, family, owned_pool_origins, readonly_device_views)
        if platform == "ascend":
            encoder_raw = _ascend_encoder_arguments(encoder_raw)
        elif platform == "hexagon":
            encoder_raw = {**encoder_raw, "platform": platform}
        call.update(encoder(encoder_raw))
        _bind_explicit_task_recipe(call, raw)
        call["participation_active"] = _exclusive_participation_active(raw)
        norm_owner = (_canonical_norm_stats_execution_active(raw, call)
                      if encoder is _norm_stats_call else None)
        if norm_owner is not None:
            participation = call["participation_active"]
            call["participation_active"] = (
                norm_owner if participation == "True" else participation
                if norm_owner in {"True", participation}
                else f"({participation}) & ({norm_owner})"
            )
        _bind_rendered_operands(call, raw, family)
        calls.append(call)
    return calls
__all__ = ["prepare_kernel_calls", "register_family_encoder", "supports_vectorized_q8"]
