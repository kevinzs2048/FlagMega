# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qualcomm Hexagon v73 (cDSP) target, S3 skeleton.

Capability values are measured or taken from the ISA (2026-11-23/24):
HMX operands FP16 and u8 x int8 (no BF16; FP8 only from v79), HVX 128-byte
vectors, 8 MB VTCM. The planner services are placeholders reused from the
NVIDIA machine, exactly as the AMD target did at its first step; they are
replaced by Hexagon policies in P3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from flagmega.errors import IRSchemaError
from flagmega.ir import Placement
from flagmega.targets.amd.machine import _AmdRdnaMachine
from flagmega.targets.ntt_options import NttTargetOptions
from flagmega.targets.pyntt import PyNttTarget


@dataclass(frozen=True)
class HexagonV73Capability:
    arch: str = "v73"
    # One DSP software thread runs the entry (see ftt/arch/hexagon).
    warp_size: int = 1
    # Placeholder for the borrowed SM90 launch verifier only (it checks the Triton
    # launch plan, e.g. num_warps * warp_size). The C++ entry itself runs one
    # thread (renderer: block_threads = 1 on platform "hexagon"). P3 replaces the
    # verifier and removes these values.
    max_threads_per_block: int = 1024
    max_threads_per_sm: int = 1024
    max_registers_per_sm: int = 32
    # VTCM, the closest analogue of a CTA's shared memory.
    max_shared_memory_bytes: int = 8 << 20
    hvx_vector_bytes: int = 128
    hmx_input_formats: tuple = ("fp16", "u8xint8")
    supports_fp8: bool = False
    supports_fp8_mma: bool = False
    supports_async_copy: bool = False
    # One participant: the whole grid is co-resident and a grid barrier is a
    # memory fence (ftt/arch/hexagon), so grid-cooperative kernels are valid.
    supports_cooperative_grid: bool = True
    supports_tma: bool = False
    supports_warp_specialize: bool = False
    supports_grid_sync: bool = True
    supports_mma_v3: bool = False
    supports_wmma: bool = False

    def __post_init__(self) -> None:
        for name in ("warp_size", "max_threads_per_block", "max_threads_per_sm", "max_registers_per_sm",
                     "max_shared_memory_bytes", "hvx_vector_bytes"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise IRSchemaError(f"HexagonV73Capability {name} must be positive.")
        object.__setattr__(self, "hmx_input_formats", tuple(self.hmx_input_formats))

    @property
    def gfx_arch(self) -> str:
        return self.arch

    @property
    def package_profile(self) -> str:
        return f"hexagon-{self.arch}"

    @property
    def features(self) -> frozenset[str]:
        return frozenset({"hvx", "hmx_fp16", "hmx_u8i8", "cooperative_grid", "grid_sync"})

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        return tuple(sorted({str(value) for value in requirements} - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {"schema": "flagmega.hexagon-capability/v1", "arch": self.arch, "warp_size": self.warp_size,
                "max_threads_per_block": self.max_threads_per_block, "max_threads_per_sm": self.max_threads_per_sm,
                "max_registers_per_sm": self.max_registers_per_sm,
                "max_shared_memory_bytes": self.max_shared_memory_bytes, "hvx_vector_bytes": self.hvx_vector_bytes,
                "hmx_input_formats": list(self.hmx_input_formats)}

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "HexagonV73Capability":
        if data.get("schema") != "flagmega.hexagon-capability/v1":
            raise IRSchemaError(f"Unsupported Hexagon capability schema {data.get('schema')!r}.")
        return cls(**{k: v for k, v in data.items() if k != "schema"})


# Implementations whose C++ template only serves native GGUF weights: they
# do not use the FP8 instructions their GPU catalog entry requires.
_NATIVE_ONLY_CPP = frozenset({"tir.block_fp8.simt", "tir.matmul_glu.simt"})


def hexagon_implementation_model():
    """The portable catalog restricted to what the C++ (FTT) backend renders here.

    An implementation stays when its family/variant has a C++ template, it
    needs no CUDA tensor-map descriptor or transfer pipeline, and the v73
    capability provides its requirements. These generic FTT kernels are the
    correctness baseline; Hexagon-specific (HVX/HMX) variants are added per
    family and preferred over them.
    """
    from dataclasses import replace
    from flagmega.codegen.cpp.templates import CppKernelTemplateSpec, CppTemplateRegistry
    from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model

    model = portable_triton_implementation_model()
    capability = HexagonV73Capability()
    # A generic template, or this target's kernels/<family>/platforms/hexagon/v73/<variant>.
    registry = CppTemplateRegistry()
    has_template = lambda family, variant: registry.available(
        CppKernelTemplateSpec(family, variant, "hexagon", capability.arch))
    implementations = []
    for implementation in model.implementations:
        if implementation.id in _NATIVE_ONLY_CPP:
            implementation = replace(implementation, requires=())
        if implementation.family == "paged_attention_partial":
            # The HMX prefill path renders probability_rounding online_fp16
            # (the template refuses it on any other path).
            implementation = replace(implementation, facts={**implementation.facts, "online_fp16_probabilities": True})
        if (implementation.facts.get("host_tensor_descriptor") or implementation.transfer_pipeline is not None
                or implementation.shared_workspaces or not capability.supports(implementation.requires)
                or not has_template(implementation.family, implementation.variant)):
            continue
        implementations.append(implementation)
    supported = {value.id for value in implementations}
    preferences = {family: tuple(candidate for candidate in candidates if candidate in supported)
                   for family, candidates in model.preferences.items()}
    return replace(model, implementations=tuple(implementations),
                   preferences={family: values for family, values in preferences.items() if values},
                   name="hexagon-v73-cpp/v1")


class HexagonV73Machine(_AmdRdnaMachine):
    codegen_platform = "hexagon"

    def __init__(self, capability: HexagonV73Capability | None = None, *, implementation_model=None) -> None:
        super().__init__(capability or HexagonV73Capability(),
                         implementation_model=implementation_model or hexagon_implementation_model())
        self.codegen_architecture = "v73"
        self.name = "hexagon-v73"
        self.policy_version = "hexagon-v73-machine/v0"

    def default_ntt_options(self) -> NttTargetOptions:
        # One participant; the kernels own their HVX threads and HMX use.
        return NttTargetOptions(placements=(Placement((1, 1), "yx", "bb"),), vector_lane_bytes=128,
                                vector_max_axes=1, packing_vector_bytes=128, packing_k_pack=2)

    def bufferization_options(self):
        from dataclasses import replace as _replace
        opts = super().bufferization_options()
        # On Hexagon cDSP, `block_local_data` lives in shared DDR dmabuf (not on-chip SRAM;
        # VTCM is `shared`), so allow up to 256 MiB for PF512 wide-stream models (e.g. HC=4 Qwen4)
        # while first-fit still allocates only exact peak bytes (~48 MiB for PF256, ~96 MiB for PF512).
        spaces = tuple(
            _replace(ms, maximum_bytes=256 * 1024 * 1024) if ms.name == "block_local_data" else ms
            for ms in opts.memory_spaces
        )
        return _replace(opts, memory_spaces=spaces)


class HexagonV73Target(PyNttTarget):
    name = "hexagon-v73"
    policy_version = "pyntt-hexagon-v73/v0"
    # One DSP participant owns the whole attention context.
    single_participant_attention = True
    # Entry tensors arrive contiguous: an innermost-axis pack of one is a view
    # (a pipelined model part takes the previous part's hidden state as is).
    entry_parameter_pack_views = True

    def __init__(self, capability: HexagonV73Capability | None = None, *, options: NttTargetOptions | None = None,
                 triton_implementation_model=None, **kwargs):
        machine = HexagonV73Machine(capability, implementation_model=triton_implementation_model)
        super().__init__(machine, target_name=self.name, policy_version=self.policy_version,
                         options=options or machine.default_ntt_options(),
                         triton_implementation_model=triton_implementation_model, **kwargs)


__all__ = ["HexagonV73Capability", "HexagonV73Machine", "HexagonV73Target", "hexagon_implementation_model"]
