# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target registry."""

from flagmega.targets.base import Target, get_target, register_target, target_names
from flagmega.targets.nvidia_sm90 import NvidiaSm90Target, Sm90Capability
from flagmega.targets.nvidia_sm120 import NvidiaSm120Target, NvidiaSm120TargetFtt, NvidiaSm120Machine, Sm120Capability
from flagmega.targets.ntt import NttTarget
from flagmega.targets.ntt_options import NttTargetOptions, PyNttTargetOptions
from flagmega.targets.pyntt import PyNttTarget
from flagmega.targets.ftt import FttTarget
from flagmega.targets.ftt_options import FttTargetOptions, PyFttTargetOptions
from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.machine import FttTargetMachine, NttTargetMachine
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.iluvatar_bi_v150 import (
    IluvatarBiV150Capability,
    IluvatarBiV150Machine,
    IluvatarBiV150Target,
)
from flagmega.targets.nvidia_sm89 import NvidiaSm89Target
from flagmega.targets.amd_gfx1100 import AmdGfx1100Target
from flagmega.targets.amd_gfx1201 import AmdGfx1201Target
from flagmega.targets.hexagon_v73 import HexagonV73Target

register_target(NvidiaSm90Target())
register_target(NvidiaSm120Target())
register_target(IluvatarBiV150Target())
register_target(NvidiaSm89Target())
register_target(AmdGfx1100Target())
register_target(AmdGfx1201Target())
register_target(HexagonV73Target())

__all__ = [
    "IluvatarBiV150Capability",
    "IluvatarBiV150Machine",
    "IluvatarBiV150Target",
    "FttTargetOptions",
    "PyFttTargetOptions",
    "FttTargetMachine",
    "FttTarget",
    "NttTarget",
    "NttTargetMachine",
    "NttTargetOptions",
    "PyNttTargetOptions",
    "PyNttTarget",
    "NvidiaSm120TargetFtt",
    "PyFttTarget",
    "NvidiaSm90Target",
    "NvidiaSm90Machine",
    "NvidiaSm120Target",
    "NvidiaSm120Machine",
    "Sm120Capability",
    "Sm90Capability",
    "Target",
    "get_target",
    "register_target",
    "target_names",
]
