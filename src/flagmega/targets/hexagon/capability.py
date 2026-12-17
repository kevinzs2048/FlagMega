# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-architecture facts of a Hexagon cDSP.

A new Hexagon generation is one more ``HexagonCapability`` value here, one
facade module in ``flagmega/targets`` and one row of ``_HEXAGON_BUILD_DEFAULTS``
in ``flagmega/codegen/cpp/build.py``. ``docs/guides/hexagon.md`` lists the steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from flagmega.errors import IRSchemaError

_SCHEMA = "flagmega.hexagon-capability/v1"


@dataclass(frozen=True)
class HexagonCapability:
    """What the compiler may assume about one cDSP architecture."""

    arch: str
    # VTCM, the closest analogue of a CTA's shared memory.
    max_shared_memory_bytes: int = 8 << 20
    hvx_vector_bytes: int = 128
    # Operand formats of the matrix unit the kernels use. HMX has no BF16.
    hmx_input_formats: tuple[str, ...] = ("fp16", "u8xint8")
    # One DSP software thread runs the entry (ftt/arch/hexagon); the kernels own their HVX workers.
    warp_size: int = 1
    # Limits read by the launch verifier shared with the GPU targets. It checks the
    # Triton-shaped launch plan; the C++ entry itself always runs one thread.
    max_threads_per_block: int = 1024
    max_threads_per_sm: int = 1024
    max_registers_per_sm: int = 32
    # One participant: the whole grid is co-resident and a grid barrier is a
    # memory fence (ftt/arch/hexagon), so grid-cooperative kernels are valid.
    supports_cooperative_grid: bool = True
    supports_grid_sync: bool = True
    supports_fp8: bool = False
    supports_fp8_mma: bool = False
    supports_async_copy: bool = False
    supports_tma: bool = False
    supports_warp_specialize: bool = False
    supports_mma_v3: bool = False
    supports_wmma: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.arch, str) or not (self.arch[:1] == "v" and self.arch[1:].isdigit()):
            raise IRSchemaError(f"Hexagon arch must look like 'v73', got {self.arch!r}.")
        for name in ("warp_size", "max_threads_per_block", "max_threads_per_sm", "max_registers_per_sm",
                     "max_shared_memory_bytes", "hvx_vector_bytes"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise IRSchemaError(f"HexagonCapability {name} must be positive.")
        object.__setattr__(self, "hmx_input_formats", tuple(self.hmx_input_formats))

    @property
    def target_name(self) -> str:
        return f"hexagon-{self.arch}"

    @property
    def package_profile(self) -> str:
        return self.target_name

    @property
    def features(self) -> frozenset[str]:
        return frozenset({"hvx", "cooperative_grid", "grid_sync",
                          *("hmx_" + name.replace("xint", "i") for name in self.hmx_input_formats)})

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        return tuple(sorted({str(value) for value in requirements} - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {"schema": _SCHEMA, "arch": self.arch, "warp_size": self.warp_size,
                "max_threads_per_block": self.max_threads_per_block, "max_threads_per_sm": self.max_threads_per_sm,
                "max_registers_per_sm": self.max_registers_per_sm,
                "max_shared_memory_bytes": self.max_shared_memory_bytes, "hvx_vector_bytes": self.hvx_vector_bytes,
                "hmx_input_formats": list(self.hmx_input_formats)}

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "HexagonCapability":
        if data.get("schema") != _SCHEMA:
            raise IRSchemaError(f"Unsupported Hexagon capability schema {data.get('schema')!r}.")
        return cls(**{key: value for key, value in data.items() if key != "schema"})


#: QCS9075 / QCS8550 class cDSP.
HEXAGON_V73 = HexagonCapability("v73")
#: Snapdragon X2 Elite (X2EE) cDSP.
HEXAGON_V81 = HexagonCapability("v81")

__all__ = ["HEXAGON_V73", "HEXAGON_V81", "HexagonCapability"]
