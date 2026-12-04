# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.ir.ops.nn.bind_norm_stats import BindNormStats
from flagmega.ir.ops.nn.delta_rule_block_update import DeltaRuleBlockUpdate
from flagmega.ir.ops.nn.delta_rule_chunk_transfer import DeltaRuleChunkTransfer, DeltaRuleChunkFixup, DeltaRuleChunkedBlockUpdate
from flagmega.ir.ops.nn.delta_rule_coefficients import DeltaRuleCoefficients
from flagmega.ir.ops.nn.delta_rule_gates import DeltaRuleGates
from flagmega.ir.ops.nn.delta_rule_log_prefix import DeltaRuleLogPrefix
from flagmega.ir.ops.nn.dense_matmul_glu import DenseMatMulGlu
from flagmega.ir.ops.nn._dsa_indexer_state import DsaIndexerState, DsaIndexerStateConfig
from flagmega.ir.ops.nn.dsa_indexer import DsaIndexer
from flagmega.ir.ops.nn.dsa_paged_attention import DsaPagedAttention
from flagmega.ir.ops.nn.embedding import Embedding
from flagmega.ir.ops.nn.interleaved_projection import InterleavedProjection
from flagmega.ir.ops.nn.gated_delta_net import GatedDeltaNet
from flagmega.ir.ops.nn.gated_norm_apply import GatedNormApply
from flagmega.ir.ops.nn.gdn_convolution import GatedDeltaNetConvolution
from flagmega.ir.ops.nn.gdn_recurrent_core import GatedDeltaNetRecurrentCore
from flagmega.ir.ops.nn.gdn_state_slice import GatedDeltaNetStateSlice
from flagmega.ir.ops.nn.greedy_sample import GreedySample
from flagmega.ir.ops.nn.routed_experts import RoutedExperts
from flagmega.ir.ops.nn.kda import KdaConvolution, KdaRecurrentCore
from flagmega.ir.ops.nn.kda_gated_recurrent_core import KdaGatedRecurrentCore
from flagmega.ir.ops.nn.kda_gated_step import KdaGatedStep
from flagmega.ir.ops.nn.kda_input_projection import KdaInputProjection
from flagmega.ir.ops.nn.partitioned_linear import PartitionedLinear
from flagmega.ir.ops.nn.partitioned_block_scaled_linear import PartitionedBlockScaledLinear
from flagmega.ir.ops.nn.l2_normalization import L2Normalization
from flagmega.ir.ops.nn.layer_norm import LayerNorm
from flagmega.ir.ops.nn.matmul_glu import MatMulGlu
from flagmega.ir.ops.nn.mhc_post import MhcPost
from flagmega.ir.ops.nn.mhc_pre import MhcPre
from flagmega.ir.ops.nn.mla_projection import MlaProjection
from flagmega.ir.ops.nn.norm_apply import NormApply
from flagmega.ir.ops.nn.norm_stats import NormStats
from flagmega.ir.ops.nn.packed_dense_matmul_glu import PackedDenseMatMulGlu
from flagmega.ir.ops.nn.packed_matmul_glu import PackedMatMulGlu
from flagmega.ir.ops.nn.packed_qwen3_paged_attention import PackedQwen3PagedAttention
from flagmega.ir.ops.nn.paged_attention import PagedAttention
from flagmega.ir.ops.nn.partitioned_sparse_experts_down import PartitionedSparseExpertsDown
from flagmega.ir.ops.nn.qkv_parallel_linear import QKVParallelLinear
from flagmega.ir.ops.nn.qkv_rope_with_cache import QKVRoPEWithCache
from flagmega.ir.ops.nn.qwen3_paged_attention import Qwen3PagedAttention
from flagmega.ir.ops.nn.requantize_block_scaled_fp8 import RequantizeBlockScaledFP8
from flagmega.ir.ops.nn.rms_norm import RMSNorm
from flagmega.ir.ops.nn import routed_experts
from flagmega.ir.ops.nn import fp32_router_logits
from flagmega.ir.ops.nn.rope import RoPE
from flagmega.ir.ops.nn.rotary_embedding import RotaryEmbedding
from flagmega.ir.ops.nn.rotary_cache_table import RotaryCacheTable
from flagmega.ir.ops.nn.softmax import Softmax
from flagmega.ir.ops.nn.sparse_experts import SparseExperts
from flagmega.ir.ops.nn.sparse_experts_combine import SparseExpertsCombine, SparseExpertsWeightedSum
from flagmega.ir.ops.nn.sparse_experts_dispatch import SparseExpertsDispatch
from flagmega.ir.ops.nn.sparse_experts_down import SparseExpertsDown
from flagmega.ir.ops.nn.sparse_experts_gate_up import SparseExpertsGateUp
from flagmega.ir.ops.nn.staged_routing import StagedRouting
from flagmega.ir.ops.nn.update_paged_attention_kv_cache import (
    UpdatePagedAttentionKVCache,
)
from flagmega.ir.ops.nn.update_paged_attention_kv_cache_pair import UpdatePagedAttentionKVCachePair
from flagmega.ir.ops.nn.vectorized_rms_norm import VectorizedRMSNorm

__all__ = [
    "DeltaRuleGates",
    "L2Normalization",
    "DeltaRuleBlockUpdate",
    "DeltaRuleLogPrefix",
    "DeltaRuleCoefficients",
    "Softmax", "KdaConvolution", "KdaRecurrentCore", "KdaGatedRecurrentCore", "KdaGatedStep", "StagedRouting",
    "MhcPre", "MhcPost",
    "MlaProjection", "KdaInputProjection", "PartitionedLinear", "PartitionedBlockScaledLinear",
    "RequantizeBlockScaledFP8",
    "Embedding", "InterleavedProjection",
    "DenseMatMulGlu",
    "DsaIndexer",
    "DsaIndexerState",
    "DsaIndexerStateConfig",
    "DsaPagedAttention",
    "GatedDeltaNet",
    "GatedDeltaNetConvolution",
    "GatedDeltaNetRecurrentCore",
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
    "NormStats",
    "QKVParallelLinear",
    "QKVRoPEWithCache",
    "RMSNorm",
    "Qwen3PagedAttention",
    "VectorizedRMSNorm",
]

from .iq4_xs_q8_1_glu import IQ4XSQ8_1Glu
from .iq4_xs_q8_1_interleaved_projection import IQ4XSQ8_1InterleavedProjection
