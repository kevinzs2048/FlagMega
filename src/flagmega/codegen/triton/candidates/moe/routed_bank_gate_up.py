# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct-bank gate/up task coverage."""

from math import lcm

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.passes.tir.canonicalize_planar_routed_q4_weights import planar_routed_q4_bindings

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal


FAMILY = "routed_bank_gate_up"


def _implementation(tile, warps, pair_unroll, prefetch):
    if (tile, warps) == (8, 8) and pair_unroll == 2 and not prefetch:
        variant = "dp4a_iq4_xs"
    else:
        variant = f"dp4a_iq4_xs_t{tile}w{warps}"
        if pair_unroll != 2:
            variant += f"_u{pair_unroll}"
        if prefetch:
            variant += "_prefetch"
    return TritonImplementation(
        f"tir.{FAMILY}.{variant}",
        FAMILY,
        "dp4a_iq4_xs",
        {"tile_n": tile, "compute_num_warps": warps, "pair_unroll": pair_unroll,
         "prefetch": prefetch},
        {"architecture": "sm90", "weight_encoding": "IQ4_XS", "fusion_row_alignment": 8},
        requires=("ptx",),
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip",
               "default_maxnreg": 64, "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )


def _v3_implementation(tile, warps):
    return TritonImplementation(
        f"tir.{FAMILY}.dp4a_iq4_xs_v3_t{tile}w{warps}",
        FAMILY,
        "dp4a_iq4_xs",
        {"tile_n": tile, "compute_num_warps": warps, "v3": True,
         "cache": ".cs", "pre_load": True, "pipeline": True},
        {"architecture": "sm90", "weight_encoding": "IQ4_XS", "fusion_row_alignment": 8},
        requires=("ptx",),
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip",
               "default_maxnreg": 64, "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )


def _v4_implementation(tile, warps, fp32_simt, cache=".cs", no_smem=False):
    arithmetic = "simt" if fp32_simt else "dp4a"
    variant = f"{arithmetic}_iq4_xs_v4_t{tile}w{warps}"
    if cache != ".cs":
        variant += "_" + (cache[1:] or "default")
    if no_smem:
        variant += "_no_smem"
    return TritonImplementation(
        f"tir.{FAMILY}.{variant}",
        FAMILY,
        "dp4a_iq4_xs",
        {"tile_n": tile, "compute_num_warps": warps, "v4": True, "fp32_simt": fp32_simt,
         "cache": cache, "pre_load": not no_smem, "pipeline": not fp32_simt},
        {"architecture": "sm90", "weight_encoding": "IQ4_XS", "fusion_row_alignment": 8},
        requires=("ptx",),
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip",
               "default_maxnreg": 64, "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )


PIPELINE_GEOMETRIES = ((4, 4), (8, 4), (8, 8), (16, 4), (16, 8), (16, 16), (32, 8))


SM90_IMPLEMENTATIONS = tuple(
    _implementation(tile, warps, pair_unroll, prefetch)
    for tile, warps in ((8, 8), (4, 4), (8, 4), (16, 4), (16, 8))
    for pair_unroll in (2, 4)
    for prefetch in (False, True)
) + tuple(
    _v3_implementation(tile, warps)
    for tile, warps in ((8, 8), (8, 4), (16, 4), (16, 8), (32, 8), (32, 16))
) + tuple(
    _v4_implementation(tile, warps, fp32_simt)
    for tile, warps in ((8, 8), (8, 4), (16, 4), (16, 8), (16, 16), (32, 8), (32, 16))
    for fp32_simt in (False, True)
) + tuple(
    _v4_implementation(tile, warps, False, cache, no_smem)
    for tile, warps in PIPELINE_GEOMETRIES
    for cache in (".cs", ".cg", "")
    for no_smem in ((False, True) if tile == warps else (False,))
    if (tile, warps) == (4, 4) or cache != ".cs" or no_smem
)


def supports_routed_bank_gate_up(implementation, encoding, routes, width, rows):
    contract = implementation.contract
    return (contract.get("weight_encoding") == encoding and contract.get("route_count", routes) == routes
            and width % contract.get("k_alignment", 1) == 0
            and (contract.get("masked_rows") or rows % implementation.parameters["tile_n"] == 0))


def routed_bank_task_mapping(target, implementation, rows, *, groups=1):
    tile = implementation.parameters["tile_n"]
    if implementation.parameters.get("persistent_grid"):
        total_tasks = groups * ((rows + tile - 1) // tile)
        cores = getattr(target.machine.capability, "vector_core_num", None) or (2 * target.machine.topology.sm_count)
        return TaskLaunchRecipe(min(cores, total_tasks), 1, "ordinary").to_data()
    return TaskLaunchRecipe(groups * rows, tile, "ordinary").to_data()


def routed_bank_parameters(target, implementation, rows, width, routes, *, gate_up):
    groups = routes if gate_up else 1
    mode = implementation.parameters.get("routed_schedule")
    if mode is None:
        return {"task_mapping": routed_bank_task_mapping(target, implementation, rows, groups=groups)}
    tile = implementation.parameters["tile_n"]
    cores = target.machine.capability.vector_core_num
    base_tasks = groups * (rows // tile)
    if not base_tasks:
        return None
    # Keep the schedule within the bounded activation hoist used by its kernel.
    if width > 8192:
        return None
    splits, route_groups = 1, 1
    if mode == "split_k":
        full_wave = lcm(cores, base_tasks) // base_tasks
        steps = width // (implementation.parameters["blk_blocks"] * 32)
        if not 1 < full_wave <= steps:
            return None
        splits = full_wave
    elif mode == "per_route":
        if not 1 < routes <= cores or base_tasks * routes < cores:
            return None
        route_groups = routes
    total_groups = groups * splits * route_groups
    return {
        "routed_vector_cores": cores,
        "routed_k_splits": splits,
        "routed_route_groups": route_groups,
        "task_mapping": routed_bank_task_mapping(target, implementation, rows, groups=total_groups),
    }


def supports_routed_bank_layout(implementation, node, module, weight_indices):
    return not implementation.parameters.get("planar_q4_0") or all(
        planar_routed_q4_bindings(module, node, index) is not None for index in weight_indices
    )


class RoutedBankGateUpCandidateProvider:
    op_names = frozenset({"nn.routed_bank_gate_up"})

    def propose(self, node, context):
        mesh = effective_execution_mesh(context.module, node)
        is_dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        if not is_dynamic and context.target.codegen_platform != "amd":
            return None
        routes, rows = (dim.fixed_value for dim in tensor_of(node.type).shape)
        width = tensor_of(context.module.node_map[node.inputs[0]].type).shape[1].fixed_value
        architecture = context.target.codegen_architecture
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters=(parameters if is_dynamic else {}),
            )
            for implementation in context.implementations(FAMILY)
            if implementation.contract.get("architecture", architecture) == architecture
            and supports_routed_bank_gate_up(implementation, node.attrs["weight_encoding"], routes, width, rows)
            and supports_routed_bank_layout(implementation, node, context.module, (2, 3))
            and (parameters := routed_bank_parameters(context.target, implementation, rows, width, routes,
                                                     gate_up=True)) is not None
        )
        if not candidates:
            return None
        if context.target.codegen_platform != "ascend":
            default = context.choose_default(FAMILY, candidates, node=node, portable_fallback=candidates[0].id)
            return TritonCandidateProposal(candidates, default)
        baseline = next((candidate for candidate in candidates if not candidate.parameters.get("routed_schedule")),
                        candidates[0])
        cores = getattr(context.target.machine.capability, "vector_core_num", None)
        baseline_tasks = routes * (rows // baseline.parameters["tile_n"])
        # The split trades a launch for the idle tail of a partial second wave.
        can_use_schedule = baseline.parameters.get("planar_q4_0_tile_n") and cores and cores < baseline_tasks < 2 * cores
        default = candidates[0] if can_use_schedule else baseline
        return TritonCandidateProposal(candidates, default.id)
