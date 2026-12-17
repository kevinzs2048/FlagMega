# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT target facade for the Hexagon v81 (Snapdragon X2 Elite) cDSP."""

from flagmega.targets.hexagon import HEXAGON_V81, HexagonTarget


class HexagonV81Target(HexagonTarget):
    name = HEXAGON_V81.target_name
    policy_version = "pyftt-hexagon-v81/v1"
    default_capability = HEXAGON_V81


__all__ = ["HexagonV81Target"]
