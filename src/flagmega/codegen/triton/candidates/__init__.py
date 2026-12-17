# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reviewed Triton candidate-family providers."""

from flagmega.targets.nvidia.ops.attention.mla import NvidiaMlaProjectionSemanticTIRCandidateProvider
from flagmega.targets.nvidia.ops.recurrent.kda_input_projection import KdaInputProjectionCandidateProvider
from flagmega.targets.nvidia.ops.matmul.partitioned_linear import PartitionedLinearCandidateProvider
from flagmega.targets.nvidia.ops.quantized.partitioned_block_scaled_linear import PartitionedBlockScaledLinearCandidateProvider

from .norm.add_norm_stats import AddNormStatsCandidateProvider
from .norm.vectorized_add_norm_stats import VectorizedAddNormStatsCandidateProvider
from .attention.attention_primitives import AttentionPrimitiveSemanticTIRCandidateProvider
from .core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    TritonCandidateProvider,
    TritonCandidateProviderRegistry,
)
from .recurrent.delta_rule import DeltaRuleCandidateProvider
from .moe.fp32_router_logits import Fp32RouterLogitsCandidateProvider
from .matmul.interleaved_projection import InterleavedProjectionCandidateProvider
from flagmega.codegen.triton.candidates.residual.gated_residual_inject import GatedResidualInjectCandidateProvider
from flagmega.codegen.triton.candidates.quantized.swiglu_block_scaled_matmul import SwigluBlockScaledMatMulCandidateProvider
from .matmul.dense_matmul import DenseMatmulCandidateProvider, MatMulNormStatsCandidateProvider
from .matmul.dense_matmul_glu import DenseMatmulGluCandidateProvider
from .matmul.rms_packed_dense_matmul_glu import RmsPackedDenseMatmulGluCandidateProvider
from .matmul.partial_rms_packed_dense_matmul_glu import PartialRmsPackedDenseMatmulGluCandidateProvider
from .matmul.split_k_dense_glu import SplitKDenseGluCandidateProvider
from .distributed.distributed_boxing import DistributedBoxingCandidateProvider
from .norm.gather_reduce_add_norm_apply import (
    GatherReduceAddNormApplyCandidateProvider,
)
from .norm.gather_reduce_norm_apply import (
    GatherReduceNormApplySemanticTIRCandidateProvider,
)
from .norm.normalization import (
    GatedNormApplyCandidateProvider,
    NormApplyCandidateProvider,
    NormStatsCandidateProvider,
)
from .matmul.packed_qkv import PackedQKVSemanticTIRCandidateProvider
from .attention.paged_attention_split import OrdinaryPagedAttentionCandidateProvider, PagedAttentionSplitSemanticTIRCandidateProvider
from .attention.qkv_rope_with_cache import QKVRoPEWithCacheSemanticTIRCandidateProvider
from .elementwise.reduction import ReductionCandidateProvider
from .moe.routed_bank_gate_up import RoutedBankGateUpCandidateProvider
from .moe.routed_bank_down import RoutedBankDownCandidateProvider
from .moe.routed_experts import RoutedExpertsCandidateProvider
from flagmega.codegen.triton.candidates.recurrent.kda import KdaCandidateProvider
from flagmega.codegen.triton.candidates.residual.mhc import MhcCandidateProvider
from flagmega.codegen.triton.candidates.moe.staged_routing import StagedRoutingCandidateProvider
from flagmega.codegen.triton.candidates.quantized.block_scaled import (
    BlockFp8CandidateProvider, GatedBlockFp8CandidateProvider, MatmulGluCandidateProvider,
)
from flagmega.codegen.triton.candidates.residual.hyper_connections import (
    HcPreCandidateProvider, HyperInjectCandidateProvider,
)
from flagmega.codegen.triton.candidates.elementwise.elementwise import ElementwiseCandidateProvider
from flagmega.codegen.triton.candidates.embedding.embedding import EmbeddingCandidateProvider
from flagmega.codegen.triton.candidates.recurrent.gdn import GdnCandidateProvider
from flagmega.codegen.triton.candidates.sampling.greedy_sample import GreedySampleCandidateProvider
from flagmega.codegen.triton.candidates.norm.rms_norm import RmsNormCandidateProvider
from .moe.sparse_experts import SparseExpertsCandidateProvider
from .tensor.static_tensor import StaticTensorCandidateProvider
from .tensor.tensor_transform import TensorTransformCandidateProvider


def default_triton_candidate_registry(
    *, add_norm_stats_provider: TritonCandidateProvider | None = None,
    norm_stats_provider: TritonCandidateProvider | None = None,
    norm_apply_provider: TritonCandidateProvider | None = None,
) -> TritonCandidateProviderRegistry:
    registry = TritonCandidateProviderRegistry()
    for provider in (
            ElementwiseCandidateProvider(),
            TensorTransformCandidateProvider(),
            ReductionCandidateProvider(),
            StaticTensorCandidateProvider(),
            KdaCandidateProvider(),
            KdaInputProjectionCandidateProvider(),
            PartitionedLinearCandidateProvider(),
            PartitionedBlockScaledLinearCandidateProvider(),
            MhcCandidateProvider(),
            StagedRoutingCandidateProvider(),
            RoutedBankGateUpCandidateProvider(),
            RoutedBankDownCandidateProvider(),
            DeltaRuleCandidateProvider(),
            SparseExpertsCandidateProvider(),
            Fp32RouterLogitsCandidateProvider(),
            BlockFp8CandidateProvider(),
            GatedBlockFp8CandidateProvider(),
            HcPreCandidateProvider(),
            HyperInjectCandidateProvider(),
            SwigluBlockScaledMatMulCandidateProvider(),
            GatedResidualInjectCandidateProvider(),
            InterleavedProjectionCandidateProvider(),
            MatmulGluCandidateProvider(),
            DenseMatmulGluCandidateProvider(),
            RmsPackedDenseMatmulGluCandidateProvider(),
            PartialRmsPackedDenseMatmulGluCandidateProvider(),
            SplitKDenseGluCandidateProvider(),
            EmbeddingCandidateProvider(),
            GreedySampleCandidateProvider(),
            RoutedExpertsCandidateProvider(),
            RmsNormCandidateProvider(),
            norm_stats_provider or NormStatsCandidateProvider(),
            norm_apply_provider or NormApplyCandidateProvider(),
            GatedNormApplyCandidateProvider(),
            PackedQKVSemanticTIRCandidateProvider(),
            PagedAttentionSplitSemanticTIRCandidateProvider(),
            OrdinaryPagedAttentionCandidateProvider(),
            AttentionPrimitiveSemanticTIRCandidateProvider(),
            NvidiaMlaProjectionSemanticTIRCandidateProvider(),
            QKVRoPEWithCacheSemanticTIRCandidateProvider(),
            GatherReduceNormApplySemanticTIRCandidateProvider(),
            GatherReduceAddNormApplyCandidateProvider(),
            DenseMatmulCandidateProvider(),
            MatMulNormStatsCandidateProvider(),
            add_norm_stats_provider or AddNormStatsCandidateProvider(),
            VectorizedAddNormStatsCandidateProvider(),
            GdnCandidateProvider(),
            DistributedBoxingCandidateProvider(),
    ):
        registry.add(provider)
    return registry


__all__ = [
    "DeltaRuleCandidateProvider",
    "SparseExpertsCandidateProvider",
    "Fp32RouterLogitsCandidateProvider",
    "ReductionCandidateProvider",
    "TensorTransformCandidateProvider",
    "BlockFp8CandidateProvider",
    "InterleavedProjectionCandidateProvider",
    "AttentionPrimitiveSemanticTIRCandidateProvider",
    "DenseMatmulCandidateProvider",
    "MatMulNormStatsCandidateProvider",
    "AddNormStatsCandidateProvider",
    "GatherReduceAddNormApplyCandidateProvider",
    "DenseMatmulGluCandidateProvider",
    "RmsPackedDenseMatmulGluCandidateProvider",
    "PartialRmsPackedDenseMatmulGluCandidateProvider",
    "ElementwiseCandidateProvider",
    "DistributedBoxingCandidateProvider",
    "EmbeddingCandidateProvider",
    "GdnCandidateProvider",
    "GreedySampleCandidateProvider",
    "RoutedExpertsCandidateProvider",
    "MatmulGluCandidateProvider",
    "MhcCandidateProvider",
    "GatedNormApplyCandidateProvider",
    "NormApplyCandidateProvider",
    "NormStatsCandidateProvider",
    "PackedQKVSemanticTIRCandidateProvider",
    "PagedAttentionSplitSemanticTIRCandidateProvider",
    "QKVRoPEWithCacheSemanticTIRCandidateProvider",
    "GatherReduceNormApplySemanticTIRCandidateProvider",
    "RmsNormCandidateProvider",
    "TritonCandidateContext",
    "TritonCandidateProposal",
    "TritonCandidateProvider",
    "TritonCandidateProviderRegistry",
    "default_triton_candidate_registry",
]
