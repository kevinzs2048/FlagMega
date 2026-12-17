# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qualcomm Hexagon (cDSP) machine profiles and the target base they share."""

from flagmega.targets.hexagon.capability import HEXAGON_V73, HEXAGON_V81, HexagonCapability
from flagmega.targets.hexagon.machine import HexagonMachine, HexagonPackingPolicy, hexagon_implementation_model
from flagmega.targets.hexagon.target import HexagonTarget

__all__ = [
    "HEXAGON_V73",
    "HEXAGON_V81",
    "HexagonCapability",
    "HexagonMachine",
    "HexagonPackingPolicy",
    "HexagonTarget",
    "hexagon_implementation_model",
]
