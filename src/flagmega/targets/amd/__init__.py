# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD RDNA FlagMega target machine package (FlagMega-on-Radeon)."""

from flagmega.targets.amd.capability import (
    AmdCapability,
    Gfx1100Capability,
    Gfx1151Capability,
    Gfx1201Capability,
)
from flagmega.targets.amd.machine import AmdGfx1100Machine, AmdGfx1151Machine, AmdGfx1201Machine

__all__ = [
    "AmdCapability",
    "Gfx1100Capability",
    "Gfx1151Capability",
    "Gfx1201Capability",
    "AmdGfx1100Machine",
    "AmdGfx1151Machine",
    "AmdGfx1201Machine",
]
