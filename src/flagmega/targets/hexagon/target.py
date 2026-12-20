# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT facade shared by the Hexagon targets."""

from __future__ import annotations

from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.targets.hexagon.capability import HexagonCapability
from flagmega.targets.hexagon.machine import HexagonMachine, HexagonPackingPolicy
from flagmega.targets.pyftt import PyFttTarget


class HexagonTarget(PyFttTarget):
    """Subclasses name one ``HexagonCapability`` as ``default_capability``."""

    default_capability: HexagonCapability
    # Entry tensors arrive contiguous: an innermost-axis pack of one is a view
    # (a pipelined model part takes the previous part's hidden state as is).
    entry_parameter_pack_views = True
    # hexagon_fusion.py pairs an add with the norm_stats call that reads it, so the add kernel writes both results.
    combines_add_norm_stats = False

    def __init__(self, capability: HexagonCapability | None = None, *, options: FttTargetOptions | None = None,
                 triton_implementation_model=None, packing_policy=None, **policies) -> None:
        machine = HexagonMachine(capability or self.default_capability,
                                 implementation_model=triton_implementation_model)
        options = options or machine.default_ftt_options()
        super().__init__(
            machine, target_name=self.name, policy_version=self.policy_version, options=options,
            packing_policy=packing_policy or HexagonPackingPolicy(
                vector_bytes=options.packing_vector_bytes, k_pack=options.packing_k_pack),
            triton_implementation_model=triton_implementation_model, **policies,
        )


__all__ = ["HexagonTarget"]
