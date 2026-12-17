# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidates of nn.routed_experts: router, top-k, experts and shared gate as one kernel over native GGUF stacks."""

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal, _proposal
from flagmega.ir import Node


class RoutedExpertsCandidateProvider:
    op_names = frozenset({"nn.routed_experts"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        del node
        candidates = tuple(context.configure_implementation(implementation)
                           for implementation in context.implementations("routed_experts"))
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default("routed_experts", candidates))


__all__ = ["RoutedExpertsCandidateProvider"]
