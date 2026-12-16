# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD RDNA physical target-machine profile (FlagMega-on-Radeon T0).

This registers a selectable amd-gfx1100 / amd-gfx1201 machine with real RDNA
capability + a single-GPU (degenerate 1-device) mesh. The *planner* services
(implementation model, bufferization, package, verifier, launch, workspaces)
are, for T0, reused from the NVIDIA machine as PLACEHOLDERS — they are only
invoked once a module is compiled past propose-tir, which is the T1-T5 scope.
They let the target construct and register; replacing each with an RDNA policy
(WMMA microkernels, LDS memory spaces, mbarrier sync, RDNA cost model) is the
remaining Target work.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import IRModule, Placement
from flagmega.errors import IRVerificationError
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.ir.distributed_inference import tensor_of
from flagmega.rules.ftt.decompose_paged_attention import (
    head_divisible_paged_attention_split_plan,
)
from flagmega.targets.amd.capability import (
    AmdCapability,
    Gfx1100Capability,
    Gfx1151Capability,
    Gfx1201Capability,
)
from flagmega.targets.selection import CapabilitySelectionPolicy
from flagmega.passes.graph.norm.norm_stats import fold_widening_norm_stats_casts
from flagmega.passes.auto_distributed.realization import (
    SameChipParameterViewReshardRealizationPolicy,
)
from flagmega.targets.topology import DeviceTopologyProfile, bound_transfer_pipeline_to_shared_memory
from flagmega.passes.auto_distributed.operation_cost import (
    DistributedOperationCostModel,
)
from flagmega.passes.auto_distributed.reshard_cost import (
    DistributedReshardCostModel,
)

# T0 placeholders — reused from the NVIDIA machine until RDNA policies land.
from flagmega.targets.portable_triton_implementations import (
    portable_triton_implementation_model as _placeholder_implementation_model,
)
from flagmega.targets.nvidia.memory import (
    sm90_bufferization_options as _placeholder_bufferization_options,
)
from flagmega.targets.nvidia.package import (
    sm90_codegen_package_plan as _placeholder_codegen_package_plan,
)
from flagmega.targets.nvidia.launch import (
    sm90_launch_parameters as _placeholder_launch_parameters,
)
from flagmega.targets.nvidia.verifier import verify_sm90_module as _placeholder_verify_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces


class _AmdRdnaMachine:
    """Physical services for an RDNA device, independent of FTT graph rules."""

    codegen_platform = "amd"
    # Keep native IQ4 query/gate projections in the block-scaled MatMul family
    # so they use the RDNA GEMV instead of the generic interleaved kernel.
    forms_interleaved_projection = False

    def __init__(self, capability: AmdCapability, *, implementation_model=None) -> None:
        self.capability = capability
        self.codegen_architecture = capability.gfx_arch
        self.name = f"amd-{capability.gfx_arch}"
        self.policy_version = f"amd-{capability.gfx_arch}-machine/v0"
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    @property
    def roofline_topology(self):
        # RDNA workgroups use the existing 128-owner cooperative profile.
        # The device-specific DRAM model uses reference board rates.
        if self.codegen_architecture == "gfx1100":
            return DeviceTopologyProfile("amd-rdna3-reference", 48, 96 << 20, 960, 2500)
        if self.codegen_architecture == "gfx1151":
            return DeviceTopologyProfile("amd-rdna3.5-strix-halo", 20, 32 << 20, 220, 2900)
        return DeviceTopologyProfile("amd-rdna4-reference", 32, 64 << 20, 640, 2970)

    def default_ftt_options(self) -> FttTargetOptions:
        # The placement is the on-chip physical block hierarchy ("bb") that tiles
        # a megakernel across the block grid of a single GPU -- not a device mesh.
        # It must stay non-degenerate (at least one block axis extent > 1) or the
        # paged-attention decomposition has no block axis to split across.
        mesh = (8, 8) if self.codegen_architecture == "gfx1151" else (8, 16)
        return FttTargetOptions(
            placements=(Placement(mesh, "yx", "bb"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def paged_attention_split_plan(self, module, placements):
        """Split decode attention context on the smallest axis that keeps heads sharded.

        RDNA decode keeps every query head count divisible by the blocks left
        after the context split. For 24 heads this selects x on an 8x16 mesh
        and y on an 8x24 mesh. Prefill and meshes with no shardable axis fall
        back to the workload plan.
        """

        query_heads = []
        for node in module.nodes:
            if node.op != "nn.paged_attention":
                continue
            layout = tuple(node.attrs["layout"])
            shape = tensor_of(node.type).shape
            seq = shape[layout.index("seq")]
            heads = shape[layout.index("head")]
            if not (seq.is_fixed and seq.fixed_value == 1 and heads.is_fixed):
                return None
            query_heads.append(heads.fixed_value)
        return head_divisible_paged_attention_split_plan(placements, query_heads)

    # RDNA runs the whole model as ONE cooperative megakernel: every workgroup
    # in the launch grid must be co-resident for the grid barriers to make
    # progress. Upstream's portable kernels are tuned for NVIDIA's independent
    # (non-cooperative) launch and use compute_num_warps=16; on RDNA that many
    # warps raises per-block register residency so high that the grid's blocks
    # cannot all co-reside on the available WGPs, and the grid barrier
    # deadlocks. Cap the warp count so the cooperative launch fits. (Perf tuning
    # of RDNA-native tiles is later Target work; correctness first.)
    _COOPERATIVE_MAX_WARPS = 4

    # RDNA parameter defaults for the machine's own model. A recipe-supplied
    # model keeps its parameters. GDN recurrent: 16-value state tiles (the AMD
    # template computes head-only q/k and gates once per head, so wider tiles
    # mean fewer serialized per-tile load/update chains).
    _RDNA_PARAMETERS = {"tir.gdn_recurrent.persistent": {"tile_state": (128, 16)}}

    def distributed_reshard_realization_policy(self):
        # Restoring a function's distributed parameter otherwise copies it into
        # every block before each use; a same-chip view reads it in place.
        return SameChipParameterViewReshardRealizationPolicy()

    def pre_vectorization_rewrite(self, module):
        # Lets each RMSNorm's statistics fuse with its residual add and be
        # threaded to the next layer instead of running as cast + stats calls.
        return fold_widening_norm_stats_casts(module)

    def triton_implementation_model(self, supplied=None):
        # The cooperative warp cap is a correctness invariant for the grid-wide
        # launch, so it must apply to ANY implementation model -- including one
        # supplied by a recipe/tutorial via the target. Returning a caller's
        # model uncapped let its compute_num_warps=16 kernels blow the RDNA
        # register budget (needs ~127K regs, SM capacity 65536) and deadlock the
        # grid barrier. A caller-supplied model is preserved (its other params
        # survive), subject to the cap and the exclusion of NVIDIA's threaded
        # FMA template.
        model = (
            supplied
            if supplied is not None
            else self._implementation_model
            if self._implementation_model is not None
            else _placeholder_implementation_model()
        )

        def _cap_cooperative_warps(impl):
            params = dict(impl.parameters)
            warps = params.get("compute_num_warps")
            if warps is not None and warps > self._COOPERATIVE_MAX_WARPS:
                params["compute_num_warps"] = self._COOPERATIVE_MAX_WARPS
                return replace(impl, parameters=params)
            return impl

        def _rdna_parameters(impl):
            if supplied is not None or self._implementation_model is not None or impl.id not in self._RDNA_PARAMETERS:
                return impl
            return replace(impl, parameters={**impl.parameters, **self._RDNA_PARAMETERS[impl.id]})

        return replace(
            model,
            implementations=tuple(
                _cap_cooperative_warps(bound_transfer_pipeline_to_shared_memory(_rdna_parameters(impl), self.capability))
                for impl in model.implementations
                if impl.variant != "packed_k_major_threaded_fma"
            ),
            use_cost_model=model.use_cost_model or (supplied is None and self._implementation_model is None),
        )

    def bufferization_options(self):
        return _placeholder_bufferization_options(self.capability)

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def distributed_operation_cost_model(self):
        # Placeholder RDNA numbers; retune for gfx1100/gfx1201 in a later pass.
        return DistributedOperationCostModel(
            block_local_read_bytes_per_cycle=1024,
            block_local_write_bytes_per_cycle=1024,
            block_local_latency_cycles=20,
            elementwise_elements_per_cycle=64,
            simt_fma_per_cycle=32,
            tensor_core_mac_per_cycle=512,
            dp4a_mac_per_cycle=128,
            inter_chip_read_bytes_per_cycle=13,
            inter_chip_write_bytes_per_cycle=13,
            inter_chip_collective_latency_cycles=37500,
            chip_global_read_bytes_per_cycle=1024,
            chip_global_write_bytes_per_cycle=1024,
            chip_global_latency_cycles=300,
            block_synchronization_cycles=25,
            grid_synchronization_cycles=2200,
            identity=f"amd.{self.codegen_architecture}-target-op-cost/v0",
        )

    def selection_policy(self, options: FttTargetOptions):
        del options
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return attach_workspace_requirements(
            node, candidates, module, mesh_hierarchy=mesh_hierarchy
        )

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        return _placeholder_launch_parameters(module, kernel_nodes)

    def plan_codegen_package(self, module, kernel_nodes, options: FttTargetOptions) -> dict[str, object]:
        return _placeholder_codegen_package_plan(module, kernel_nodes, self.capability, options)

    def verify(
        self,
        module: IRModule,
        *,
        target_name: str,
        target_backend: str,
        policy_version: str,
        target_options: FttTargetOptions,
        implementation_model,
    ) -> None:
        if module.stage in {
            "selected_tir",
            "canonicalized_tir",
            "microkernel_candidates",
            "selected_microkernels",
            "packaged_tir",
            "memory_placed_tir",
            "allocated_tir",
            "scheduled_tir",
            "synchronized_tir",
            "bufferized_tir",
        }:
            expected = {
                "target_backend": target_backend,
                "target_machine": self.name,
                "target_machine_policy": self.policy_version,
            }
            mismatches = {
                name: (value, module.metadata.get(name))
                for name, value in expected.items()
                if module.metadata.get(name) != value
            }
            if mismatches:
                raise IRVerificationError(
                    f"AMD backend/machine identity differs from the active target: {mismatches}.",
                    stage=module.stage,
                )
        _placeholder_verify_module(
            module,
            self.capability,
            target_name=target_name,
            policy_version=policy_version,
            target_options=target_options,
            implementation_model=implementation_model,
        )


class AmdGfx1100Machine(_AmdRdnaMachine):
    def __init__(self, capability: AmdCapability | None = None, *, implementation_model=None) -> None:
        super().__init__(capability or Gfx1100Capability(), implementation_model=implementation_model)


class AmdGfx1151Machine(_AmdRdnaMachine):
    def __init__(self, capability: AmdCapability | None = None, *, implementation_model=None) -> None:
        super().__init__(capability or Gfx1151Capability(), implementation_model=implementation_model)

    def triton_implementation_model(self, supplied=None):
        from flagmega.codegen.triton.implementation import TritonImplementation

        model = super().triton_implementation_model(supplied=supplied)
        if supplied is not None or self._implementation_model is not None:
            return model
        extra = (
            TritonImplementation(
                "tir.dense_matmul.scalar_gemv_tn16",
                "dense_matmul",
                "gemv",
                {"block_k": 64, "tile_n": 16},
                contract={
                    "supports_local_row_loop": True,
                    "input_kind": "logical",
                    "epilogue": "none",
                    "vectorization_kind": "scalar",
                    "distribution_kind": "canonical",
                },
                facts={"portable_triton": True},
            ),
            TritonImplementation(
                "tir.dense_matmul.scalar_split_k_gemv",
                "dense_matmul",
                "split_k_gemv",
                {"block_k": 64, "split_k_block_k": 64, "tile_n": 16},
                contract={
                    "supports_local_row_loop": True,
                    "input_kind": "logical",
                    "epilogue": "none",
                    "vectorization_kind": "scalar",
                    "distribution_kind": "reduction_split",
                },
                facts={"chip_visible_partial_owners": True, "portable_triton": True},
            ),
            TritonImplementation(
                "tir.dense_matmul.scalar_split_k_n_gemv",
                "dense_matmul",
                "split_k_gemv",
                {"block_k": 64, "split_k_block_k": 64, "tile_n": 16},
                contract={
                    "supports_local_row_loop": True,
                    "input_kind": "logical",
                    "epilogue": "none",
                    "vectorization_kind": "scalar",
                    "distribution_kind": "output_reduction_split",
                },
                facts={"chip_visible_partial_owners": True, "portable_triton": True},
            ),
            TritonImplementation(
                "tir.dense_matmul.warp_gemv",
                "dense_matmul",
                "warp_gemv",
                {"tile_n": 4, "compute_num_warps": 4},
                facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"},
            ),
            TritonImplementation(
                "tir.dense_matmul.warp_gemv_t64",
                "dense_matmul",
                "warp_gemv",
                {"tile_n": 64, "compute_num_warps": 4},
                facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"},
            ),
            TritonImplementation(
                "tir.routed_bank_gate_up.amd_dp4a_q4_k",
                "routed_bank_gate_up",
                "amd_dp4a_q4_k",
                {"tile_n": 16, "compute_num_warps": 4},
                {"weight_encoding": "Q4_K"},
                facts={
                    "required_codegen_backend": "triton",
                    "portable_triton": False,
                    "source_memory_scope": "chip",
                    "result_memory_scope": "chip",
                    "internal_grid_barriers": 0,
                },
            ),
            TritonImplementation(
                "tir.routed_bank_down.amd_dp4a_q4_k",
                "routed_bank_down",
                "amd_dp4a_q4_k",
                {"tile_n": 8, "compute_num_warps": 4},
                {"weight_encoding": "Q4_K", "k_alignment": 256},
                facts={
                    "required_codegen_backend": "triton",
                    "portable_triton": False,
                    "source_memory_scope": "chip",
                    "result_memory_scope": "chip",
                    "internal_grid_barriers": 0,
                },
            ),
            TritonImplementation(
                "tir.greedy_sample.local_argmax",
                "greedy_sample",
                "distributed_argmax",
                {"vocab_tile": 1024, "single_owner": True},
                {"tie_break": "lowest_index", "single_owner": True},
                facts={"portable_triton": True, "internal_grid_barriers": 0},
            ),
            # Ordinary split-N GEMV for FP32 x BF16 -> FP32 (HC down/up, router, QSA indexer).
            TritonImplementation(
                "tir.dense_matmul.amd_split_n_f32_bf16_k256",
                "dense_matmul",
                "split_n_gemv",
                {"tile_n": 32, "block_k": 256, "compute_num_warps": 4},
                {
                    "supports_local_row_loop": True,
                    "input_kind": "logical",
                    "epilogue": "none",
                    "vectorization_kind": "scalar",
                    "distribution_kind": "canonical",
                    "required_input_dtype": "float32",
                    "required_weight_dtype": "bfloat16",
                    "required_output_dtype": "float32",
                    "transpose_b": True,
                    "supports_task_launch_recipe": True,
                    "requires_dynamic_mesh": True,
                    "max_k": 256,
                },
                facts={"portable_triton": True, "required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            TritonImplementation(
                "tir.dense_matmul.amd_split_n_f32_f32_k2048",
                "dense_matmul",
                "split_n_gemv",
                {"tile_n": 4, "block_k": 512, "compute_num_warps": 4},
                {
                    "supports_local_row_loop": True,
                    "input_kind": "logical",
                    "epilogue": "none",
                    "vectorization_kind": "scalar",
                    "distribution_kind": "canonical",
                    "required_input_dtype": "float32",
                    "required_weight_dtype": "float32",
                    "required_output_dtype": "float32",
                    "transpose_b": True,
                    "supports_task_launch_recipe": True,
                    "requires_dynamic_mesh": True,
                },
                facts={"portable_triton": True, "required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            TritonImplementation(
                "tir.dense_matmul.amd_split_n_f32_bf16_k2048",
                "dense_matmul",
                "split_n_gemv",
                {"tile_n": 4, "block_k": 512, "compute_num_warps": 4},
                {
                    "supports_local_row_loop": True,
                    "input_kind": "logical",
                    "epilogue": "none",
                    "vectorization_kind": "scalar",
                    "distribution_kind": "canonical",
                    "required_input_dtype": "float32",
                    "required_weight_dtype": "bfloat16",
                    "required_output_dtype": "float32",
                    "transpose_b": True,
                    "supports_task_launch_recipe": True,
                    "requires_dynamic_mesh": True,
                    "min_k": 512,
                    "max_k": 4096,
                },
                facts={"portable_triton": True, "required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            TritonImplementation(
                "tir.dense_matmul.amd_split_n_f32_bf16_k8192",
                "dense_matmul",
                "split_n_gemv",
                {"tile_n": 2, "block_k": 1024, "compute_num_warps": 4},
                {
                    "supports_local_row_loop": True,
                    "input_kind": "logical",
                    "epilogue": "none",
                    "vectorization_kind": "scalar",
                    "distribution_kind": "canonical",
                    "required_input_dtype": "float32",
                    "required_weight_dtype": "bfloat16",
                    "required_output_dtype": "float32",
                    "transpose_b": True,
                    "supports_task_launch_recipe": True,
                    "requires_dynamic_mesh": True,
                    "min_k": 4097,
                },
                facts={"portable_triton": True, "required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            # Ordinary row-task Q4_K / Q6_K x ggml_q8_1 DP4A projections (zero grid sync, low VGPRs).
            TritonImplementation(
                "tir.block_fp8.amd_q4_k_dp4a_t64",
                "block_fp8",
                "simt",
                {"tile_n": 16, "amd_q4_k_dp4a": True, "dp4a_tile_n": 64, "compute_num_warps": 4},
                {"weight_encoding": "Q4_K", "min_n": 8192},
                facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            TritonImplementation(
                "tir.block_fp8.amd_q4_k_dp4a_t8",
                "block_fp8",
                "simt",
                {"tile_n": 16, "amd_q4_k_dp4a": True, "dp4a_tile_n": 8, "compute_num_warps": 4},
                {"weight_encoding": "Q4_K", "max_n": 4096},
                facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            TritonImplementation(
                "tir.block_fp8.amd_q6_k_dp4a_t64",
                "block_fp8",
                "simt",
                {"tile_n": 16, "amd_q6_k_dp4a": True, "dp4a_tile_n": 64, "compute_num_warps": 4},
                {"weight_encoding": "Q6_K", "min_n": 8192},
                facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            TritonImplementation(
                "tir.block_fp8.amd_q6_k_dp4a_t8",
                "block_fp8",
                "simt",
                {"tile_n": 16, "amd_q6_k_dp4a": True, "dp4a_tile_n": 8, "compute_num_warps": 4},
                {"weight_encoding": "Q6_K", "max_n": 4096},
                facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
            ),
            TritonImplementation(
                "tir.routed_bank_down.amd_dp4a_q6_k",
                "routed_bank_down",
                "amd_dp4a_q6_k",
                {"tile_n": 8, "compute_num_warps": 4},
                {"weight_encoding": "Q6_K", "k_alignment": 256},
                facts={
                    "required_codegen_backend": "triton",
                    "portable_triton": False,
                    "source_memory_scope": "chip",
                    "result_memory_scope": "chip",
                    "internal_grid_barriers": 0,
                },
            ),
            *(
                TritonImplementation(
                    f"tir.{family}.amd_chip_local",
                    family,
                    "local",
                    {"elements_per_program": 256 if family == "hc_pre_collapse" else 512},
                    facts={
                        "portable_triton": True,
                        "source_memory_scope": "chip",
                        "result_memory_scope": "chip",
                        "internal_grid_barriers": 0,
                    },
                )
                for family in ("hc_pre_norm", "hc_pre_down_gate", "hc_pre_collapse")
            ),
        )
        preferences = {
            **model.preferences,
            "hc_pre_norm": ("tir.hc_pre_norm.amd_chip_local", *model.preferences.get("hc_pre_norm", ())),
            "hc_pre_down_gate": ("tir.hc_pre_down_gate.amd_chip_local", *model.preferences.get("hc_pre_down_gate", ())),
            "hc_pre_collapse": ("tir.hc_pre_collapse.amd_chip_local", *model.preferences.get("hc_pre_collapse", ())),
            "greedy_sample": ("tir.greedy_sample.local_argmax", *model.preferences.get("greedy_sample", ())),
            "dense_matmul": (
                "tir.dense_matmul.amd_split_n_f32_bf16_k256",
                "tir.dense_matmul.amd_split_n_f32_f32_k2048",
                "tir.dense_matmul.amd_split_n_f32_bf16_k2048",
                "tir.dense_matmul.amd_split_n_f32_bf16_k8192",
                *model.preferences.get("dense_matmul", ()),
            ),
            "block_fp8": (
                "tir.block_fp8.amd_q4_k_dp4a_t64",
                "tir.block_fp8.amd_q4_k_dp4a_t8",
                "tir.block_fp8.amd_q6_k_dp4a_t64",
                "tir.block_fp8.amd_q6_k_dp4a_t8",
                *model.preferences.get("block_fp8", ()),
            ),
        }
        return replace(model, implementations=(*model.implementations, *extra), preferences=preferences)


class AmdGfx1201Machine(_AmdRdnaMachine):
    def __init__(self, capability: AmdCapability | None = None, *, implementation_model=None) -> None:
        super().__init__(capability or Gfx1201Capability(), implementation_model=implementation_model)


__all__ = ["AmdGfx1100Machine", "AmdGfx1151Machine", "AmdGfx1201Machine"]
