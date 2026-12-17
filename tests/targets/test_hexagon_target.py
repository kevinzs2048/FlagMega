# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The Hexagon targets: one shared base, one capability value per architecture."""

import pytest

from flagmega.codegen.cpp.build import _HEXAGON_BUILD_DEFAULTS
from flagmega.errors import IRSchemaError
from flagmega.targets import get_target
from flagmega.targets.hexagon import HEXAGON_V73, HEXAGON_V81, HexagonCapability, HexagonTarget

CAPABILITIES = (HEXAGON_V73, HEXAGON_V81)


@pytest.mark.parametrize("capability", CAPABILITIES, ids=lambda c: c.arch)
def test_target_names_its_architecture(capability):
    target = get_target(capability.target_name)
    assert isinstance(target, HexagonTarget)
    assert target.name == f"hexagon-{capability.arch}"
    assert target.default_capability == capability


def test_every_target_has_a_toolchain():
    assert set(_HEXAGON_BUILD_DEFAULTS) == {capability.arch for capability in CAPABILITIES}


@pytest.mark.parametrize("capability", CAPABILITIES, ids=lambda c: c.arch)
def test_capability_round_trip(capability):
    assert HexagonCapability.from_data(capability.to_data()) == capability
    assert capability.supports({"hvx", "hmx_fp16"})
    assert capability.missing({"hvx", "hmx_bf16"}) == ("hmx_bf16",)


@pytest.mark.parametrize("arch", ["81", "v", "vx", ""])
def test_capability_rejects_a_malformed_architecture(arch):
    with pytest.raises(IRSchemaError):
        HexagonCapability(arch)
