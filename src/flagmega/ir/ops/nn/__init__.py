# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.ir.ops.nn.norm.add_rms_norm_q8_prepare import AddRMSNormQ8Prepare
from flagmega.ir.ops.nn.norm.bind_norm_stats import BindNormStats
from flagmega.ir.ops.nn.recurrent.delta_rule_block_update import DeltaRuleBlockUpdate
from flagmega.ir.ops.nn.recurrent.delta_rule_chunk_transfer import DeltaRuleChunkTransfer, DeltaRuleChunkFixup, DeltaRuleChunkedBlockUpdate
from flagmega.ir.ops.nn.recurrent.delta_rule_coefficients import DeltaRuleCoefficients
from flagmega.ir.ops.nn.recurrent.delta_rule_gates import DeltaRuleGates
from flagmega.ir.ops.nn.recurrent.delta_rule_log_prefix import DeltaRuleLogPrefix
from flagmega.ir.ops.nn.matmul.dense_matmul_glu import DenseMatMulGlu
from flagmega.ir.ops.nn.attention._dsa_indexer_state import DsaIndexerState, DsaIndexerStateConfig
from flagmega.ir.ops.nn.moe.routed_bank_gate_up import RoutedBankGateUp
from flagmega.ir.ops.nn.moe.routed_bank_down import RoutedBankDown
from flagmega.ir.ops.nn.recurrent.ple import PleGate, PleGatedNorm, PleGroupedGate, PleShortConv
from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer
from flagmega.ir.ops.nn.residual.qwen4_hc_pre import Qwen4HcPre
from flagmega.ir.ops.nn.attention.dsa_indexer import DsaIndexer
from flagmega.ir.ops.nn.attention.dsa_paged_attention import DsaPagedAttention
from flagmega.ir.ops.nn.attention.dsa_paged_attention_gated import DsaPagedAttentionGated
from flagmega.ir.ops.nn.embedding.token_embedding import Embedding
from flagmega.ir.ops.nn.matmul.interleaved_projection import InterleavedProjection
from flagmega.ir.ops.nn.recurrent.gated_delta_net import GatedDeltaNet
from flagmega.ir.ops.nn.norm.gated_norm_apply import GatedNormApply
from flagmega.ir.ops.nn.recurrent.gdn_convolution import GatedDeltaNetConvolution
from flagmega.ir.ops.nn.recurrent.gdn_fused_q8 import GdnFusedQ8
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import GatedDeltaNetRecurrentCore
from flagmega.ir.ops.nn.recurrent.gdn_state_slice import GatedDeltaNetStateSlice
from flagmega.ir.ops.nn.sampling.greedy_sample import GreedySample
from flagmega.ir.ops.nn.recurrent.kda import KdaConvolution, KdaRecurrentCore
from flagmega.ir.ops.nn.recurrent.kda_gated_recurrent_core import KdaGatedRecurrentCore
from flagmega.ir.ops.nn.recurrent.kda_gated_step import KdaGatedStep
from flagmega.ir.ops.nn.recurrent.kda_input_projection import KdaInputProjection
from flagmega.ir.ops.nn.matmul.partitioned_linear import PartitionedLinear
from flagmega.ir.ops.nn.quantized.partitioned_block_scaled_linear import PartitionedBlockScaledLinear
from flagmega.ir.ops.nn.norm.l2_normalization import L2Normalization
from flagmega.ir.ops.nn.norm.layer_norm import LayerNorm
from flagmega.ir.ops.nn.quantized.matmul_glu import MatMulGlu
from flagmega.ir.ops.nn.quantized.gated_block_scaled_matmul import GatedBlockScaledMatMul
from flagmega.ir.ops.nn.residual.hyper_inject import HyperInject
from flagmega.ir.ops.nn.residual.hc_pre import HcPreCollapse, HcPreDownGate, HcPreNorm
from flagmega.ir.ops.nn.residual.gated_residual_inject import GatedResidualInject
from flagmega.ir.ops.nn.quantized.swiglu_block_scaled_matmul import SwigluBlockScaledMatMul
from flagmega.ir.ops.nn.residual.mhc_post import MhcPost
from flagmega.ir.ops.nn.residual.mhc_pre import MhcPre
from flagmega.ir.ops.nn.attention.mla_projection import MlaProjection
from flagmega.ir.ops.nn.norm.norm_apply import NormApply
from flagmega.ir.ops.nn.norm.dual_rms_norm_q8_prepare import DualRMSNormQ8Prepare
from flagmega.ir.ops.nn.norm.norm_apply_q8_prepare import NormApplyQ8Prepare
from flagmega.ir.ops.nn.norm.norm_stats import NormStats
from flagmega.ir.ops.nn.matmul.packed_dense_matmul_glu import PackedDenseMatMulGlu
from flagmega.ir.ops.nn.quantized.packed_matmul_glu import PackedMatMulGlu
from flagmega.ir.ops.nn.attention.packed_qwen3_paged_attention import PackedQwen3PagedAttention
from flagmega.ir.ops.nn.attention.gqa_decode_attn import GqaDecodeAttention
from flagmega.ir.ops.nn.attention.paged_attention import PagedAttention
from flagmega.ir.ops.nn.moe.partitioned_sparse_experts_down import PartitionedSparseExpertsDown
from flagmega.ir.ops.nn.matmul.qkv_parallel_linear import QKVParallelLinear
from flagmega.ir.ops.nn.attention.qkv_rope_with_cache import QKVRoPEWithCache
from flagmega.ir.ops.nn.attention.qwen3_paged_attention import Qwen3PagedAttention
from flagmega.ir.ops.nn.quantized.pack_int8_weight import PackInt8Weight
from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import PackNvfp4Weight
from flagmega.ir.ops.nn.quantized.pack_q6_k_weight import PackQ6KWeight
from flagmega.ir.ops.nn.quantized.requantize_block_scaled_fp8 import RequantizeBlockScaledFP8
from flagmega.ir.ops.nn.norm.rms_norm import RMSNorm
from flagmega.ir.ops.nn.attention.rms_norm_rope import RMSNormRoPE
from flagmega.ir.ops.nn.moe import routed_experts
from flagmega.ir.ops.nn.moe import fp32_router_logits
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.attention.rotary_embedding import RotaryEmbedding
from flagmega.ir.ops.nn.attention.rotary_cache_table import RotaryCacheTable
from flagmega.ir.ops.nn.elementwise.softmax import Softmax
from flagmega.ir.ops.nn.moe.native_routed_experts import RoutedExperts
from flagmega.ir.ops.nn.moe.sparse_experts import SparseExperts
from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsCombine, SparseExpertsWeightedSum
from flagmega.ir.ops.nn.moe.sparse_experts_dispatch import SparseExpertsDispatch
from flagmega.ir.ops.nn.moe.sparse_experts_down import SparseExpertsDown
from flagmega.ir.ops.nn.moe.sparse_experts_gate_up import SparseExpertsGateUp
from flagmega.ir.ops.nn.moe.router_staged_topk import RouterStagedTopK
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache import (
    UpdatePagedAttentionKVCache,
)
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache_pair import UpdatePagedAttentionKVCachePair
from flagmega.ir.ops.nn.norm.vectorized_rms_norm import VectorizedRMSNorm

# Preserve module attributes alongside the registered op classes.
from .attention import (
    _attention_layout as _attention_layout,
    _dsa_indexer_state as _dsa_indexer_state,
    _mla_head_distribution as _mla_head_distribution,
    _paged_attention_state as _paged_attention_state,
    _rotary_distribution as _rotary_distribution,
    dsa_indexer as dsa_indexer,
    dsa_paged_attention as dsa_paged_attention,
    dsa_paged_attention_gated as dsa_paged_attention_gated,
    gqa_decode_attn as gqa_decode_attn,
    mla_projection as mla_projection,
    packed_qwen3_paged_attention as packed_qwen3_paged_attention,
    paged_attention as paged_attention,
    qkv_rope_with_cache as qkv_rope_with_cache,
    qsa_indexer as qsa_indexer,
    qwen3_paged_attention as qwen3_paged_attention,
    rms_norm_rope as rms_norm_rope,
    rope as rope,
    rotary_cache_table as rotary_cache_table,
    rotary_embedding as rotary_embedding,
    update_paged_attention_kv_cache as update_paged_attention_kv_cache,
    update_paged_attention_kv_cache_pair as update_paged_attention_kv_cache_pair,
)
from .elementwise import (
    softmax as softmax,
)
from .matmul import (
    dense_matmul_glu as dense_matmul_glu,
    interleaved_projection as interleaved_projection,
    packed_dense_matmul_glu as packed_dense_matmul_glu,
    partitioned_linear as partitioned_linear,
    qkv_parallel_linear as qkv_parallel_linear,
)
from .moe import (
    _sparse_experts as _sparse_experts,
    partitioned_sparse_experts_down as partitioned_sparse_experts_down,
    routed_bank_down as routed_bank_down,
    routed_bank_gate_up as routed_bank_gate_up,
    sparse_experts as sparse_experts,
    sparse_experts_combine as sparse_experts_combine,
    sparse_experts_dispatch as sparse_experts_dispatch,
    sparse_experts_down as sparse_experts_down,
    sparse_experts_gate_up as sparse_experts_gate_up,
    staged_routing as staged_routing,
)
from .norm import (
    _norm as _norm,
    add_rms_norm_q8_prepare as add_rms_norm_q8_prepare,
    bind_norm_stats as bind_norm_stats,
    dual_rms_norm_q8_prepare as dual_rms_norm_q8_prepare,
    gated_norm_apply as gated_norm_apply,
    l2_normalization as l2_normalization,
    layer_norm as layer_norm,
    norm_apply as norm_apply,
    norm_apply_q8_prepare as norm_apply_q8_prepare,
    norm_stats as norm_stats,
    rms_norm as rms_norm,
    vectorized_rms_norm as vectorized_rms_norm,
)
from .quantized import (
    gated_block_scaled_matmul as gated_block_scaled_matmul,
    iq4_xs_q8_1_glu as iq4_xs_q8_1_glu,
    iq4_xs_q8_1_interleaved_projection as iq4_xs_q8_1_interleaved_projection,
    matmul_glu as matmul_glu,
    packed_matmul_glu as packed_matmul_glu,
    partitioned_block_scaled_linear as partitioned_block_scaled_linear,
    pack_int8_weight as pack_int8_weight,
    pack_nvfp4_weight as pack_nvfp4_weight,
    pack_q6_k_weight as pack_q6_k_weight,
    requantize_block_scaled_fp8 as requantize_block_scaled_fp8,
    swiglu_block_scaled_matmul as swiglu_block_scaled_matmul,
)
from .recurrent import (
    _gdn_attrs as _gdn_attrs,
    _gdn_state as _gdn_state,
    _kda_state as _kda_state,
    delta_rule_block_update as delta_rule_block_update,
    delta_rule_chunk_transfer as delta_rule_chunk_transfer,
    delta_rule_coefficients as delta_rule_coefficients,
    delta_rule_gates as delta_rule_gates,
    delta_rule_log_prefix as delta_rule_log_prefix,
    gated_delta_net as gated_delta_net,
    gdn_convolution as gdn_convolution,
    gdn_fused_q8 as gdn_fused_q8,
    gdn_recurrent_core as gdn_recurrent_core,
    gdn_state_slice as gdn_state_slice,
    kda as kda,
    kda_gated_recurrent_core as kda_gated_recurrent_core,
    kda_gated_step as kda_gated_step,
    kda_input_projection as kda_input_projection,
    ple as ple,
)
from .residual import (
    _mhc_contiguous_projection as _mhc_contiguous_projection,
    _mhc_ordered_projection as _mhc_ordered_projection,
    gated_residual_inject as gated_residual_inject,
    hc_pre as hc_pre,
    hyper_inject as hyper_inject,
    mhc_post as mhc_post,
    mhc_pre as mhc_pre,
    qwen4_hc_pre as qwen4_hc_pre,
)
from .sampling import (
    greedy_sample as greedy_sample,
)

__all__ = [
    "PleGroupedGate",
    "PleGatedNorm",
    "DeltaRuleGates",
    "L2Normalization",
    "DeltaRuleBlockUpdate",
    "DeltaRuleLogPrefix",
    "DeltaRuleCoefficients",
    "Softmax", "KdaConvolution", "KdaRecurrentCore", "KdaGatedRecurrentCore", "KdaGatedStep", "StagedRouting",
    "MhcPre", "MhcPost", "GatedBlockScaledMatMul", "HyperInject", "GatedResidualInject", "SwigluBlockScaledMatMul",
    "MlaProjection", "KdaInputProjection", "PartitionedLinear", "PartitionedBlockScaledLinear",
    "PackInt8Weight", "RequantizeBlockScaledFP8",
    "Embedding", "InterleavedProjection",
    "DenseMatMulGlu",
    "DsaIndexer",
    "DsaIndexerState",
    "DsaIndexerStateConfig",
    "DsaPagedAttention",
    "GatedDeltaNet",
    "GatedDeltaNetConvolution",
    "GatedDeltaNetRecurrentCore",
    "GdnFusedQ8",
    "GatedDeltaNetStateSlice",
    "GreedySample",
    "RoutedExperts",
    "SparseExperts",
    "SparseExpertsGateUp",
    "SparseExpertsDown",
    "PartitionedSparseExpertsDown",
    "SparseExpertsDispatch",
    "SparseExpertsCombine",
    "SparseExpertsWeightedSum",
    "MatMulGlu",
    "PackedMatMulGlu",
    "PackedDenseMatMulGlu",
    "PackedQwen3PagedAttention",
    "PagedAttention",
    "RoPE",
    "RotaryEmbedding",
    "UpdatePagedAttentionKVCache",
    "UpdatePagedAttentionKVCachePair",
    "BindNormStats",
    "LayerNorm",
    "GatedNormApply",
    "NormApply",
    "AddRMSNormQ8Prepare",
    "DualRMSNormQ8Prepare",
    "NormApplyQ8Prepare",
    "NormStats",
    "QKVParallelLinear",
    "QKVRoPEWithCache",
    "RMSNorm",
    "Qwen3PagedAttention",
    "VectorizedRMSNorm",
]

from .tensor import image_primitives
from .quantized import nvfp4
from .quantized.iq4_xs_q8_1_glu import IQ4XSQ8_1Glu
from .quantized.iq4_xs_q8_1_interleaved_projection import IQ4XSQ8_1InterleavedProjection
