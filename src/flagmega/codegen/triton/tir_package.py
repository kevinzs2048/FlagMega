# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a bufferized TIR function graph without model reconstruction."""

from __future__ import annotations

import re
from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.amd_uniform_parameters import (
    add_uniform_parameter_prologue,
    amd_uniform_parameters,
    skipped_symbols,
)
from flagmega.codegen.triton.layout.amd_prefetch import (
    add_next_invocation_qkv_prefetch,
    add_split_k_weight_tile_prefetch,
)
from flagmega.codegen.triton.programs.function_call import (
    emit_function_call_arguments,
)
from flagmega.codegen.triton.programs.function_schedule import (
    describe_function_schedule,
    memory_barriers_for_function,
)
from flagmega.codegen.triton.kernel_call_renderers import (
    prepare_kernel_calls,
)
from flagmega.codegen.triton.package_plan import (
    plain_package_value,
    require_package_plan,
)
from flagmega.codegen.triton.layout.physical_access import emit_triton_scalar_type
from flagmega.codegen.triton.programs.pipeline_source import (
    build_pipeline_source_schedule,
    function_call_storage_roots,
)
from flagmega.codegen.triton.abi.runtime_binding import (
    DEVICE_CONTEXT_ABI,
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    DEVICE_CONTEXT_MODE,
    describe_function_runtime_binding,
)
from flagmega.codegen.triton.programs.counter_lifetime import (
    call_writes_published_before_next_statement,
    counter_call_is_grid_fenced,
)
from flagmega.codegen.triton.templates import (
    COUNTER_SLOT_ARGUMENT,
    KernelTemplateSpec,
    TritonTemplateRegistry,
    module_template_target,
)
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.ir import IRModule, execution_calls_of, verify_buffer_plan, verify_module
from flagmega.ir.ops.math._block_scaled import block_scaled_precision_supports_target

from .descriptors.descriptor_resources import DescriptorResources
from .programs.kernel_programs import describe_kernel_programs


TIR_PACKAGE_DESCRIPTOR_SCHEMA = "flagmega.triton-package-descriptor/v1"


def describe_tir_package(
    module: IRModule, *, pool_function_arguments: bool = True,
    specialize_readonly_layout: bool = False,
    triton_trace=None,
    readonly_layout_policy=None,
) -> dict[str, object]:
    """Derive source-generation facts solely from executable TIR contracts.

    ``pool_function_arguments`` forwards the reusable-function calling
    convention to the source schedule; see
    ``build_pipeline_source_schedule``. A backend whose device functions take
    one pointer per buffer clears it.

    ``specialize_readonly_layout`` enables Triton's proved device weight
    addresses. C++ describes canonical calls here and selects its own layout
    later, so sharing this descriptor builder does not repack its pool twice.
    """

    try:
        verify_module(module)
    except IRVerificationError as error:
        raise CodegenError(
            str(error), stage=error.stage, node_id=error.node_id
        ) from error
    verify_buffer_plan(module)
    platform, architecture = module_template_target(module)
    # Bind each callee's aligned subviews at launch. C220 cannot recover the
    # base address of a dynamically rebased byte pool for a wide view.
    pool_function_arguments = pool_function_arguments and platform != "ascend"
    package_plan = require_package_plan(module, "tir_call_graph")
    launch = module.metadata.get("launch_contract")
    if not isinstance(launch, Mapping):
        raise CodegenError(
            "Bufferized TIR has no target launch contract.", stage=module.stage
        )
    plan_launch = package_plan.get("launch")
    if not isinstance(plan_launch, Mapping):
        raise CodegenError("TIR package plan has no launch resource contract.")

    call_abi_cache: dict[str, dict[str, object]] = {}
    root_schedule = describe_function_schedule(
        module,
        call_abi_cache=call_abi_cache,
    )
    function_names = [module.entry, *root_schedule["reachable_functions"]]
    bindings = {
        name: describe_function_runtime_binding(
            module,
            function_name=name,
            call_abi=call_abi_cache.get(name),
        )
        for name in function_names
    }
    from .abi.function_pool_abi import bank_row_strides, function_pool_origins
    owned_origins = (function_pool_origins(
        bindings, bank_row_strides(module, verify_buffer_plan(module)), entry=module.entry)
        if pool_function_arguments else {})
    encoded_calls = {
        name: prepare_kernel_calls(
            bindings[name]["call_abi"]["kernel_calls"],
            function_name=name,
            owned_pool_origins=owned_origins.get(name),
            platform=platform,
        )
        for name in function_names
    }
    nvidia_readonly_plan = None
    if readonly_layout_policy is not None:
        from .layout.nvidia_readonly_layout import plan_readonly_layout, finish_layout_data
        nvidia_readonly_plan = plan_readonly_layout(
            module, (call for calls in encoded_calls.values() for call in calls), readonly_layout_policy)
        encoded_calls = {
            name: prepare_kernel_calls(bindings[name]["call_abi"]["kernel_calls"], function_name=name,
                                       readonly_device_views=nvidia_readonly_plan.views,
                                       platform=platform,
                                       owned_pool_origins=owned_origins.get(name))
            for name in function_names
        }
    for calls in encoded_calls.values():
        for call in calls:
            if call["family"] == "greedy_sample" and call["variant"] == "distributed_argmax":
                _attach_greedy_sample_workspace_slots(call)
    trace_plan = None
    if triton_trace is not None:
        from .programs.trace_config import TracePlan
        trace_plan = TracePlan(module, bindings, encoded_calls, triton_trace)
    _verify_package_call_closure(package_plan, bindings)

    cooperative = bool(plan_launch.get("cooperative_grid", False))
    mesh = (
        _mesh_context(launch.get("grid_mesh"))
        if cooperative
        else _local_mesh(launch.get("grid_mesh"))
    )
    # A chip/node coordinate comes from the FlagCX runtime context rather
    # than the per-rank Triton launch grid.  Thread that context through every
    # generated wrapper as one tuple of runtime handles so nested calls and
    # kernel helpers observe the same topology without address specialization.
    needs_device_dptr = bool(mesh.get("mesh_requires_device_dptr", False))
    if needs_device_dptr:
        for binding in bindings.values():
            binding["signature"] = [*binding["signature"], "device_dptr"]
        for calls in encoded_calls.values():
            for call in calls:
                descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
                pointer_count = len(call["arguments"]) - len(descriptor_parameters)
                pointer_arguments = list(call["arguments"][:pointer_count])
                descriptors = list(call["arguments"][pointer_count:])
                if "device_dptr" not in pointer_arguments:
                    pointer_arguments.append("device_dptr")
                call["arguments"] = [*pointer_arguments, *descriptors]
                call["signature"] = ", ".join(call["arguments"])
    # Template-requested device counters (see TritonTemplateRegistry.counter_slots)
    # reach only the calls that use them and the functions on paths to those.
    # Each call gets its own counters, and only when the execution IR proves that
    # a grid-wide barrier separates its executions (counter_lifetime); a call
    # without that proof gets no counter_base and must not use counters.
    registry = TritonTemplateRegistry()
    template_target = module_template_target(module)
    counters_per_call = int(registry.counter_slots(*template_target))
    if counters_per_call < 0:
        raise CodegenError("A template registry requested a negative number of counters.")
    counter_families = frozenset(registry.counter_families(*template_target)) if counters_per_call else frozenset()
    counter_slots = 0
    counter_users = set()
    for name, calls in encoded_calls.items():
        for call in calls:
            if (str(call.get("family")) in counter_families
                    and counter_call_is_grid_fenced(module, name, str(call.get("call", "")))):
                call["counter_base"] = counter_slots
                counter_slots += counters_per_call
                # Whether blocks may write rows other blocks own (the tile queue).
                call["writes_published"] = call_writes_published_before_next_statement(
                    module, name, str(call.get("call", "")))
                counter_users.add(name)
    while True:
        callers = {
            name for name in function_names
            if name not in counter_users and any(
                event["kind"] == "function_call" and str(event["callee"]) in counter_users
                for event in bindings[name]["call_abi"]["events"]
            )
        }
        if not callers:
            break
        counter_users |= callers
    if module.entry not in counter_users:
        counter_slots = 0
        counter_users = set()
        for calls in encoded_calls.values():
            for call in calls:
                call.pop("counter_base", None)
                call.pop("writes_published", None)
    for name in counter_users:
        bindings[name]["signature"] = [*bindings[name]["signature"], COUNTER_SLOT_ARGUMENT]
        for call in encoded_calls[name]:
            if "counter_base" not in call:
                continue
            descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
            pointer_count = len(call["arguments"]) - len(descriptor_parameters)
            call["arguments"] = [
                *call["arguments"][:pointer_count], COUNTER_SLOT_ARGUMENT,
                *call["arguments"][pointer_count:],
            ]
            call["signature"] = ", ".join(call["arguments"])

    # Templates and validators that read a pool by its storage ask for the name runtime
    # binding gave it, since a user argument spelled like the storage may have moved it.
    for function_name, function_calls in encoded_calls.items():
        pool_names = {str(pool["storage"]): str(pool["name"]) for pool in bindings[function_name]["pools"]}
        for call in function_calls:
            call["pool_arguments"] = {
                storage: name for storage, name in pool_names.items() if name in call["arguments"]}
    root_binding = bindings[module.entry]
    replicated_block_runtime_pool = any(
        int(pool.get("scope_count", 1)) > 1
        and pool.get("scope") == "block"
        and pool.get("scope_index") == "program_id_x"
        for pool in root_binding["pools"]
    )
    root_signature = [str(value) for value in root_binding["signature"]]
    generated_descriptor_specs = DescriptorResources()
    root_actuals = {str(name): str(name) for name in root_signature}
    root_storage = {
        str(name): (str(name), 0) for name in root_signature
    }
    source_schedule = build_pipeline_source_schedule(
        module,
        bindings,
        encoded_calls,
        lambda function_name, call, actuals, storage, path, descriptor_specs: (
            _kernel_source_event(
                call,
                actuals,
                storage,
                descriptor_specs,
                path,
                memory_dependencies=(),
            )
        ),
        _instantiate_descriptor_requests,
        pool_function_arguments=pool_function_arguments,
    )
    pipeline_schedule = source_schedule if source_schedule and source_schedule["stages"] else None
    if source_schedule is not None:
        generated_descriptor_specs.extend(source_schedule["host_tensor_descriptor_specs"])
    entry_events = (
        _expand_entry_events(
            module,
            module.entry,
            bindings,
            encoded_calls,
            root_actuals,
            (),
            root_storage,
            generated_descriptor_specs,
            (),
        )
        if source_schedule is None
        else source_schedule["consumer_events"]
    )
    wrappers = [
        call
        for name in function_names
        for call in encoded_calls[name]
    ]
    device_function_names = {
        definition["function"]
        for definition in source_schedule.get("device_functions", ())
    } if source_schedule is not None else set()
    for name, calls in encoded_calls.items():
        for call in calls:
            call["device_function_parent"] = name in device_function_names
    # A stage the schedule invokes once per loop trip shares one pipe instance
    # across trips, so its template renders a trip-base offset and leaves the
    # stream open; mark those wrappers before any template sees them.
    if source_schedule is not None:
        trip_scoped, trip_dynamic = _trip_scoped_stage_calls(source_schedule)
        for call in wrappers:
            call_id = str(call.get("call"))
            if call_id in trip_scoped:
                call["trip_scoped_pipe"] = True
            if call_id in trip_dynamic:
                call["trip_scoped_dynamic"] = True
    grid_barrier_axis_groups = _attach_grid_barrier_axis_groups(
        entry_events,
        source_schedule,
        mesh,
    )
    device_window_storage = _device_window_storage(wrappers, root_binding)
    # Ordinary entries execute one program. Cooperative wrappers retain the
    # chip-local reduction groups derived from their physical buffer ABI;
    # logical mesh_size also counts device/node replicas of the allocation.
    if not cooperative:
        for call in wrappers:
            if call["family"] == "add_norm_stats":
                call["owner_count"] = 1
                call["owner_index"] = "0"
            elif call["family"] == "greedy_sample":
                call["partial_owner_count"] = 1
                call["partial_owner_index"] = "0"

    readonly_layout = (None if nvidia_readonly_plan is None else
                       dict(nvidia_readonly_plan.data["device_layout"]))
    if platform == "corex" and architecture == "bi_v150" and int(plan_launch["num_warps"]) == 16:
        from flagmega.codegen.triton.abi.corex_sme_abi import attach_flat_sme_calls
        attach_flat_sme_calls(encoded_calls, source_schedule)
        if specialize_readonly_layout:
            from flagmega.codegen.triton.layout.corex_readonly_layout import select_readonly_layouts
            readonly_layout = select_readonly_layouts(module, wrappers)
    amd_prefetch = add_next_invocation_qkv_prefetch(
        source_schedule["device_functions"] if source_schedule else (),
        encoded_calls,
        platform=platform,
        architecture=architecture,
    )
    if cooperative:
        amd_prefetch = add_split_k_weight_tile_prefetch(
            wrappers, mesh, platform=platform, architecture=architecture,
        ) or amd_prefetch
    if platform != "nvidia":
        for calls in encoded_calls.values():
            for call in calls:
                if call.get("arithmetic") == "chunk_bf16" or call.get("request_prefill") is not None:
                    raise CodegenError("KDA chunk_bf16 requires NVIDIA PTX fast math.")
                if call.get("family") == "rotary_embedding" and call.get("parameters", {}).get("bounded_accurate_trig"):
                    raise CodegenError("Bounded accurate rotary trigonometry requires NVIDIA PTX.")
                if any(call.get(key) for key in (
                    "iq4_xs_dp4a", "iq4_schedule", "q6_k_dp4a", "q6_k_dp4a_prequantized",
                    "q5_k_dp4a", "q5_k_dp4a_v2", "q5_k_dp4a_v3", "q5_k_dp4a_v4",
                )):
                    raise CodegenError("The selected quantized kernel requires NVIDIA PTX.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("decode_schedule") == "bf16_mma" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("DSA bf16_mma requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("kda_reduction_layout") == "warp_k" for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("KDA warp_k requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("norm_stats_reduction_algorithm") == "fma_1024"
        for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires the NVIDIA SM90 target.")
    if (platform != "nvidia" or architecture != "sm90") and any(
        call.get("norm_stats_reduction_layout") == "contiguous_8"
        or call.get("norm_partial_reduction") == "global_tree"
        for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("Contiguous NormStats/global-tree finalization requires the NVIDIA SM90 target.")
    if int(plan_launch["num_warps"]) < 2 and any(
        call.get("norm_stats_reduction_algorithm") == "fma_1024"
        for calls in encoded_calls.values() for call in calls
    ):
        raise CodegenError("NormStats fma_1024 requires at least two compute warps.")
    # A resumed raw TIR call also has to satisfy the approximation's target
    # contract; candidate filtering alone cannot protect this entry point.
    if any(not block_scaled_precision_supports_target(call.get("semantic_attrs", {}), platform, architecture)
           for calls in encoded_calls.values() for call in calls):
        raise CodegenError("SM90 reciprocal activation quantization requires the NVIDIA SM90 target.")
    raw_templates = package_plan.get("kernel_templates")
    if not isinstance(raw_templates, (tuple, list)):
        raise CodegenError("TIR package plan has no kernel-template closure.")
    specs = tuple(
        KernelTemplateSpec(
            str(value["kernel"]),
            str(value["variant"]),
            platform,
            architecture,
        )
        for value in raw_templates
    )
    registry = TritonTemplateRegistry()
    kernel_templates = tuple(registry.resolve(spec) for spec in specs)
    descriptor_specs = _merge_host_tensor_descriptor_specs(
        _host_tensor_descriptor_specs(package_plan, root_signature),
        tuple(generated_descriptor_specs),
        root_signature,
    )
    descriptor_names = [str(value["name"]) for value in descriptor_specs]
    offset_tables = source_schedule["function_offset_tables"] if source_schedule else []
    entry_signature = [field for name in root_signature
                       for field in (DEVICE_CONTEXT_ARGUMENTS if name == "device_dptr" else (name,))]
    signature = [*entry_signature, *descriptor_names, *(table["name"] for table in offset_tables)]
    if len(signature) != len(set(signature)):
        raise CodegenError(
            "TIR entry ABI requires unique argument names across buffers, "
            "device context, descriptors and function offset tables."
        )
    scalar_arguments = {
        str(value["name"]): str(value["scalar_dtype"])
        for value in root_binding["arguments"]
        if value.get("runtime_value_kind") == "scalar"
    }
    if needs_device_dptr:
        scalar_arguments.update({name: "int64" for name in DEVICE_CONTEXT_HANDLES})
    typed_signature_arguments = [
        f"{name}: tl.constexpr" if needs_device_dptr and name == DEVICE_CONTEXT_MODE else name
        for name in signature
    ]
    typed_signature = ",\n    ".join(
        f"{name}: {emit_triton_scalar_type(scalar_arguments[name])}" if name in scalar_arguments else typed_name
        for name, typed_name in zip(signature, typed_signature_arguments, strict=True)
    )
    external_names = {
        str(value["name"]) for value in root_binding["arguments"]
    }
    descriptor_base = len(entry_signature)
    dynamic_descriptors = [
        descriptor_base + index
        for index, spec in enumerate(descriptor_specs)
        if str(spec["source"]) in external_names
    ]
    descriptor = {
        "schema": TIR_PACKAGE_DESCRIPTOR_SCHEMA,
        "symbol": str(launch["entry"]),
        "grid": [int(value) for value in plan_launch["grid"]],
        "num_warps": int(plan_launch["num_warps"]),
        "dynamic_argument_indices": list(
            range(len(root_binding["arguments"]))
        ) + dynamic_descriptors,
        "signature_arguments": [
            name for name in signature
        ],
        "pool_arguments": {str(pool["storage"]): str(pool["name"]) for pool in root_binding["pools"]},
        "typed_signature_arguments": typed_signature_arguments,
        "signature": typed_signature,
        "scalar_arguments": list(scalar_arguments),
        "host_tensor_descriptor_specs": plain_package_value(
            descriptor_specs
        ),
        "function_offset_tables": plain_package_value(offset_tables),
        "function_schedule": plain_package_value(root_schedule),
        # The logical context is not an external buffer or memory-pool root.
        # Only the generated entry expands it into two runtime scalar handles.
        "runtime_binding": plain_package_value({
            **root_binding,
            "signature": [
                name for name in root_binding["signature"]
                if name not in {"device_dptr", COUNTER_SLOT_ARGUMENT}
            ],
        }),
        "replicated_block_runtime_pool": replicated_block_runtime_pool,
        "render_calls": wrappers,
        "mtp_state_snapshots": bool(module.metadata.get("mtp_state_snapshots", False)),
        **({"triton_readonly_device_layout": readonly_layout} if readonly_layout is not None else {}),
        **({"triton_readonly_layout": finish_layout_data(nvidia_readonly_plan, plain_package_value(descriptor_specs))}
           if nvidia_readonly_plan is not None else {}),
        "entry_events": entry_events,
        "pipeline_schedule": pipeline_schedule,
        "device_functions": source_schedule["device_functions"] if source_schedule else [],
        "amd_prefetch": amd_prefetch,
        **({"counter_slots": counter_slots, "counter_slot_argument": COUNTER_SLOT_ARGUMENT}
           if counter_slots else {}),
        "amd_uniform_parameters": amd_uniform_parameters(platform, architecture),
        "use_tle": pipeline_schedule is not None or cooperative,
        "kernel_templates": kernel_templates,
        "kernel_template_specs": plain_package_value(raw_templates),
        "platform": platform,
        "target_architecture": architecture,
        "distributed_entry": cooperative,
        "distributed_device_dptr": needs_device_dptr,
        "device_context_abi": DEVICE_CONTEXT_ABI if needs_device_dptr else None,
        # A kernel that reads a peer chip's instance addresses it inside the
        # FlagCX symmetric window, so the runtime has to register this pool
        # itself rather than a placeholder allocation.
        "device_window_storage": device_window_storage,
        "grid_barrier_axis_groups": grid_barrier_axis_groups,
        **mesh,
        **_shared_template_context(wrappers),
    }
    if trace_plan is not None:
        trace_plan.finish(descriptor)
    descriptor.update(describe_kernel_programs(module, package_plan, descriptor))
    if "persistent_window_resources" in module.metadata:
        from flagmega.ir.persistent_window import plan_window_resources

        descriptor["persistent_window_resources"] = plan_window_resources(
            module.metadata["persistent_window_resources"], root_binding["pools"],
            descriptor.get("kernels"), device_window_storage,
        )
    return descriptor


def _host_tensor_descriptor_specs(
    package_plan: Mapping[str, object],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    raw = package_plan.get("host_tensor_descriptor_specs", ())
    if not isinstance(raw, (tuple, list)):
        raise CodegenError(
            "TIR package host_tensor_descriptor_specs must be a sequence."
        )
    specs = tuple(raw)
    if any(not isinstance(value, Mapping) for value in specs):
        raise CodegenError(
            "TIR package host tensor descriptor specs must be mappings."
        )
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if (
        any(not value for value in (*names, *sources))
        or len(set(names)) != len(names)
        or set(names).intersection(root_signature)
    ):
        raise CodegenError(
            "TIR package host tensor descriptors require unique non-empty ABI "
            "names disjoint from pointer arguments."
        )
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(
            "TIR package host tensor descriptors reference unknown roots: "
            f"{unknown_sources}."
        )
    return specs


def _merge_host_tensor_descriptor_specs(
    explicit: tuple[Mapping[str, object], ...],
    generated: tuple[Mapping[str, object], ...],
    root_signature: list[str],
) -> tuple[Mapping[str, object], ...]:
    specs = (*explicit, *generated)
    names = tuple(str(value.get("name", "")) for value in specs)
    sources = tuple(str(value.get("source", "")) for value in specs)
    if any(not value for value in (*names, *sources)):
        raise CodegenError(
            "TIR package host tensor descriptors require non-empty names and sources."
        )
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise CodegenError(
            f"TIR package host tensor descriptor names are duplicated: {duplicates}."
        )
    conflicts = sorted(set(names).intersection(root_signature))
    if conflicts:
        raise CodegenError(
            "TIR package host tensor descriptor names conflict with pointer "
            f"arguments: {conflicts}."
        )
    unknown_sources = sorted(set(sources) - set(root_signature))
    if unknown_sources:
        raise CodegenError(
            "TIR package host tensor descriptors reference unknown roots: "
            f"{unknown_sources}."
        )
    return tuple(specs)


def _trip_scoped_stage_calls(source_schedule):
    """Return call ids of stages invoked once per counted-loop trip.

    The first set scales its pipe iteration by a statically known commit
    count; the second has to compute its own base at run time because the
    stream length is only known on the device.
    """

    found: set[str] = set()
    dynamic: set[str] = set()

    def walk(events):
        for event in events or ():
            if event.get("trip_scoped_pipe"):
                found.add(str(event.get("call")))
            if event.get("trip_scoped_dynamic"):
                dynamic.add(str(event.get("call")))
            if event.get("kind") == "loop":
                walk(event.get("events"))
    for role in ("consumer_events", "producer_events", "auxiliary_events"):
        walk(source_schedule.get(role))
    for definition in source_schedule.get("device_functions", ()) or ():
        schedule = definition.get("schedule") or {}
        for role in ("consumer_events", "producer_events", "auxiliary_events"):
            walk(schedule.get(role))
    return found, dynamic


def _attach_greedy_sample_workspace_slots(call):
    partials = {
        binding["formal"]: binding["buffers"][0]["abi"]
        for binding in call["workspaces"]
        if binding["formal"] in ("partial_max", "partial_index") and len(binding["buffers"]) == 1
    }
    if len(partials) != 2:
        return
    shape = tuple(partials["partial_max"]["local_capacity_shape"])
    if len(shape) != 2 or shape[0] != call["batch_capacity"]:
        return
    slots = shape[1]
    if all(tuple(abi["local_capacity_shape"]) == shape
           and abi.get("pool_scope_stride_bytes", 0) == 0
           and tuple(abi["scalar_storage_strides"]) == (slots, 1) for abi in partials.values()):
        call["partial_workspace_slots"] = slots


def _split_top_level_csv(text: str) -> list[str]:
    out, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            item = "".join(cur).strip()
            if item:
                out.append(item)
            cur = []
        else:
            cur.append(ch)
    item = "".join(cur).strip()
    if item:
        out.append(item)
    return out


def _fuse_amd_hc_program(local: dict[str, object]) -> None:
    """Fuse AMD chip-shared HC event chains to eliminate redundant grid barriers and scratch traffic."""
    if local.get("platform") != "amd":
        return
    mh = local.get("mesh_hierarchy")
    if not (isinstance(mh, (list, tuple)) and len(mh) == 2 and mh[0] * mh[1] == 64):
        return
    if local.get("tasks_per_owner", 1) != 1:
        return
    calls = list(local.get("render_calls") or ())
    if not calls:
        return
    by_sym = {c["symbol"]: dict(c) for c in calls if isinstance(c, dict) and "symbol" in c}
    removed_syms: set[str] = set()

    def _is_grid_barrier(ev: dict) -> bool:
        return ev.get("kind") == "barrier" and ev.get("scope", "grid") == "grid" and not ev.get("barrier_axis_group_key")

    def _is_local_barrier(ev: dict) -> bool:
        return ev.get("kind") == "barrier" and ev.get("scope") != "grid"

    def _rewrite_events(events: list[dict]) -> list[dict]:
        out: list[dict] = []
        i, n = 0, len(events)
        while i < n:
            # Pattern 5: staged_routing -> grid barrier -> routed_bank_gate_up (cooperative)
            p5_span = 0
            e_sr = e_gu = None
            if i + 2 < n and _is_grid_barrier(events[i + 1]):
                e_sr, e_gu, p5_span = events[i], events[i + 2], 3
            elif i + 1 < n and events[i + 1].get("barrier_before") and not _is_grid_barrier(events[i + 1]):
                e_sr, e_gu, p5_span = events[i], events[i + 1], 2
            if p5_span:
                csr = by_sym.get(e_sr.get("symbol", ""))
                cgu = by_sym.get(e_gu.get("symbol", ""))
                if (csr and cgu
                        and csr.get("family") == "staged_routing" and csr.get("variant") == "local"
                        and csr.get("rows") == 1 and csr.get("tile") == 256 and csr.get("capacity") == 256
                        and csr.get("k") == 8 and not csr.get("has_bias") and csr.get("arithmetic") == "standard"
                        and cgu.get("family") == "routed_bank_gate_up" and cgu.get("cooperative")
                        and cgu.get("routes") == 8 and cgu.get("hidden_size") == 2048):
                    gu_params = set(_split_top_level_csv(cgu.get("signature", "")))
                    if set(_split_top_level_csv(csr.get("signature", ""))) <= gu_params:
                        cgu["amd_fused_staged_routing"] = {
                            "logits_source": csr["source"],
                            "scores_out": csr["values_pointer"],
                            "ids_out": csr["indices_pointer"],
                            "scoring": csr.get("scoring", "softmax"),
                            "normalize": bool(csr.get("normalize", True)),
                            "scaling": csr.get("scaling", 1.0),
                        }
                        removed_syms.add(csr["symbol"])
                        new_gu = dict(e_gu)
                        if e_sr.get("barrier_before"):
                            new_gu["barrier_before"] = True
                            if "barrier_scope" in e_sr:
                                new_gu["barrier_scope"] = e_sr["barrier_scope"]
                        else:
                            new_gu["barrier_before"] = False
                        out.append(new_gu)
                        i += p5_span
                        continue
            # Pattern 4: shared_gate (block_fp8 K=2048 N_loc=8 Q4_K) + shared_up + elementwise/mul(silu)
            c0_gu = by_sym.get(events[i].get("symbol", ""))
            if (c0_gu and c0_gu.get("family") == "block_fp8" and c0_gu.get("weight_encoding") == "Q4_K"
                    and c0_gu.get("k") == 2048 and c0_gu.get("local_n_capacity") == 8
                    and "block_local_data" in str(c0_gu.get("result", ""))):
                j = i + 1
                while j < n and _is_local_barrier(events[j]):
                    j += 1
                c_up = by_sym.get(events[j].get("symbol", "")) if j < n else None
                if (c_up and c_up.get("family") == "block_fp8" and c_up.get("weight_encoding") == "Q4_K"
                        and c_up.get("k") == 2048 and c_up.get("local_n_capacity") == 8
                        and c_up.get("value") == c0_gu.get("value")
                        and "block_local_data" in str(c_up.get("result", ""))):
                    k = j + 1
                    while k < n and _is_local_barrier(events[k]):
                        k += 1
                    c_mul = by_sym.get(events[k].get("symbol", "")) if k < n else None
                    if (c_mul and c_mul.get("family") == "elementwise" and c_mul.get("variant") == "mul"
                            and c_mul.get("local_capacity") == 8
                            and c_mul.get("lhs") == c0_gu.get("result")
                            and c_mul.get("rhs") == c_up.get("result")
                            and any("sigmoid" in ln for ln in (c_mul.get("fusion_lines") or ()))):
                        p_g = _split_top_level_csv(c0_gu.get("signature", ""))
                        a_g = _split_top_level_csv(events[i].get("arguments", ""))
                        p_u = _split_top_level_csv(c_up.get("signature", ""))
                        a_u = _split_top_level_csv(events[j].get("arguments", ""))
                        if len(p_g) == len(a_g) and len(p_u) == len(a_u):
                            mp, ma = list(p_g), list(a_g)
                            for pn, ae in zip(p_u, a_u):
                                if pn not in mp:
                                    mp.append(pn)
                                    ma.append(ae)
                            c0_gu["signature"] = ", ".join(mp)
                            c0_gu["amd_fused_shared_gate_up"] = {
                                "up_weight": c_up["weight"],
                                "out_result": c_mul["result"],
                            }
                            removed_syms.add(c_up["symbol"])
                            removed_syms.add(c_mul["symbol"])
                            out.append({**events[i], "arguments": ", ".join(ma)})
                            i = k + 1
                            continue
            # Pattern 3: shared_expert_gate 8-call + 1-grid-barrier chain -> single fused call
            # Sequence: broadcast_to(x[2048]), [local_bar], mul(x*gate_w), grid_bar, reduce_sum,
            #           [local_bar], pad, [local_bar], sigmoid, [local_bar], broadcast_to,
            #           [local_bar], mul(shared_down*sig), [local_bar], add(routed_down+shared)
            c0 = by_sym.get(events[i].get("symbol", ""))
            if c0 and c0.get("family") == "broadcast_to" and c0.get("capacity") == 2048:
                # Scan forward through the fixed 8-op chain (allowing optional local barriers between ops)
                chain_evs = [events[i]]
                chain_cs = [c0]
                j = i + 1
                expected = [
                    ("elementwise", "mul"),
                    ("GRID_BAR", None),
                    ("reduce_sum", None),
                    ("pad", None),
                    ("elementwise", "sigmoid"),
                    ("broadcast_to", None),
                    ("elementwise", "mul"),
                    ("elementwise", "add"),
                ]
                ok = True
                for fam, var in expected:
                    while j < n and _is_local_barrier(events[j]):
                        j += 1
                    if j >= n:
                        ok = False
                        break
                    ev = events[j]
                    if fam == "GRID_BAR":
                        if not _is_grid_barrier(ev):
                            ok = False
                            break
                        j += 1
                        continue
                    c = by_sym.get(ev.get("symbol", ""))
                    if not c or c.get("family") != fam or (var is not None and c.get("variant") != var):
                        ok = False
                        break
                    chain_evs.append(ev)
                    chain_cs.append(c)
                    j += 1
                if ok and len(chain_cs) == 8:
                    # chain_cs: [0]=bcast_x, [1]=mul_xw, [2]=rsum, [3]=pad, [4]=sig, [5]=bcast_sig, [6]=mul_sd, [7]=add_out
                    c_bx, c_mxw, c_msd, c_add = chain_cs[0], chain_cs[1], chain_cs[6], chain_cs[7]
                    e_mxw, e_add = chain_evs[1], chain_evs[7]
                    if c_msd.get("local_capacity") == 32 and c_add.get("local_capacity") == 32:
                        p_mxw = _split_top_level_csv(c_mxw.get("signature", ""))
                        a_mxw = _split_top_level_csv(e_mxw.get("arguments", ""))
                        p_add = _split_top_level_csv(c_add.get("signature", ""))
                        a_add = _split_top_level_csv(e_add.get("arguments", ""))
                        if len(p_mxw) == len(a_mxw) and len(p_add) == len(a_add):
                            mp, ma = list(p_add), list(a_add)
                            for pn, ae in zip(p_mxw, a_mxw):
                                if pn not in mp:
                                    mp.append(pn)
                                    ma.append(ae)
                            c_add["signature"] = ", ".join(mp)
                            c_add["amd_fused_shared_gate_add"] = {
                                "x_src": c_bx["source"],
                                "gate_w": c_mxw["rhs"],
                                "shared_down": c_msd["lhs"],
                                "routed_down": c_add["lhs"],
                                "out_result": c_add["result"],
                            }
                            for cc_rm in chain_cs[:-1]:
                                removed_syms.add(cc_rm["symbol"])
                            new_add = {**e_add, "arguments": ", ".join(ma), "barrier_before": bool(events[i].get("barrier_before"))}
                            if events[i].get("barrier_before") and "barrier_scope" in events[i]:
                                new_add["barrier_scope"] = events[i]["barrier_scope"]
                            out.append(new_add)
                            i = j
                            continue
            # Pattern 1a: [gate, barrier, up, barrier, collapse] (explicit barrier events)
            # Pattern 1b: [gate, up(barrier_before), collapse(barrier_before)] (inline barrier_before)
            p1_span = 0
            e_gate = e_up = e_col = None
            if i + 4 < n and _is_grid_barrier(events[i + 1]) and _is_grid_barrier(events[i + 3]):
                e_gate, e_up, e_col, p1_span = events[i], events[i + 2], events[i + 4], 5
            elif (i + 2 < n and events[i + 1].get("barrier_before") and events[i + 2].get("barrier_before")
                  and not _is_grid_barrier(events[i + 1]) and not _is_grid_barrier(events[i + 2])):
                e_gate, e_up, e_col, p1_span = events[i], events[i + 1], events[i + 2], 3
            if p1_span:
                cg = by_sym.get(e_gate.get("symbol", ""))
                cu = by_sym.get(e_up.get("symbol", ""))
                cc = by_sym.get(e_col.get("symbol", ""))
                if (cg and cu and cc
                        and cg.get("family") == "hc_pre_down_gate" and cg.get("chip_shared")
                        and cu.get("family") == "dense_matmul"
                        and cc.get("family") == "hc_pre_collapse" and cc.get("chip_shared")
                        and cg.get("tokens") == 1 and cc.get("tokens") == 1
                        and cg.get("up_rank") == 256 and cu.get("local_k_capacity") == 256
                        and cc.get("hc_count") == 4 and cc.get("width") == 2048
                        and cg.get("result") == cu.get("source")
                        and cu.get("result") == cc.get("up")
                        and not (cu.get("fusion_post_lines") or ())):
                    up_params = set(_split_top_level_csv(cu.get("signature", "")))
                    if (set(_split_top_level_csv(cg.get("signature", ""))) <= up_params
                            and set(_split_top_level_csv(cc.get("signature", ""))) <= up_params):
                        cu["amd_fused_hc_collapse"] = {
                            "down": cg["down"],
                            "rank": cg["rank"],
                            "up_rank": cg["up_rank"],
                            "down_scale": cg["down_scale"],
                            "inject": cg.get("inject"),
                            "inject_in_scale": cg.get("inject_in_scale", 1.0),
                            "inject_out_scale": cg.get("inject_out_scale", 1.0),
                            "norm": cc["norm"],
                            "mixed_result": cc["result"],
                            "stream_scale": cc["stream_scale"],
                            "hc_count": cc["hc_count"],
                            "width": cc["width"],
                        }
                        removed_syms.add(cg["symbol"])
                        removed_syms.add(cc["symbol"])
                        new_up = dict(e_up)
                        if e_gate.get("barrier_before"):
                            new_up["barrier_before"] = True
                            if "barrier_scope" in e_gate:
                                new_up["barrier_scope"] = e_gate["barrier_scope"]
                        else:
                            new_up["barrier_before"] = False
                        out.append(new_up)
                        i += p1_span
                        continue
            # Pattern 2a: [hyper_inject, barrier, hc_pre_norm] or 2b: [hyper_inject, hc_pre_norm(barrier_before)]
            p2_span = 0
            e_inj = e_norm = None
            if i + 2 < n and _is_grid_barrier(events[i + 1]):
                e_inj, e_norm, p2_span = events[i], events[i + 2], 3
            elif i + 1 < n and events[i + 1].get("barrier_before") and not _is_grid_barrier(events[i + 1]):
                e_inj, e_norm, p2_span = events[i], events[i + 1], 2
            if p2_span:
                ci = by_sym.get(e_inj.get("symbol", ""))
                cn = by_sym.get(e_norm.get("symbol", ""))
                if (ci and cn
                        and ci.get("family") == "hyper_inject"
                        and cn.get("family") == "hc_pre_norm" and cn.get("chip_shared")
                        and ci.get("tokens") == 1 and cn.get("tokens") == 1
                        and ci.get("gates") == 4 and cn.get("hc_count") == 4
                        and ci.get("width") == 2048 and cn.get("width") == 2048
                        and ci.get("result") == cn.get("streams")
                        and not cn.get("residual")):
                    inj_p = _split_top_level_csv(ci.get("signature", ""))
                    inj_a = _split_top_level_csv(e_inj.get("arguments", ""))
                    norm_p = _split_top_level_csv(cn.get("signature", ""))
                    norm_a = _split_top_level_csv(e_norm.get("arguments", ""))
                    if len(inj_p) == len(inj_a) and len(norm_p) == len(norm_a):
                        merged_p = list(norm_p)
                        merged_a = list(norm_a)
                        for p_name, a_expr in zip(inj_p, inj_a):
                            if p_name not in merged_p:
                                merged_p.append(p_name)
                                merged_a.append(a_expr)
                        cn["signature"] = ", ".join(merged_p)
                        cn["amd_fused_inject"] = {
                            "streams": ci["streams"],
                            "value": ci["value"],
                            "injection": ci["injection"],
                            "result": ci["result"],
                        }
                        removed_syms.add(ci["symbol"])
                        new_norm = {**e_norm, "arguments": ", ".join(merged_a)}
                        if e_inj.get("barrier_before"):
                            new_norm["barrier_before"] = True
                            if "barrier_scope" in e_inj:
                                new_norm["barrier_scope"] = e_inj["barrier_scope"]
                        else:
                            new_norm["barrier_before"] = False
                        out.append(new_norm)
                        i += p2_span
                        continue
            out.append(events[i])
            i += 1
        # Pass 2 (Pattern 6): [rgu+route, GRID_BAR, rd, sgu, GRID_BAR, sd, sga]
        # -> [rgu+route+sgu, GRID_BAR, rd, sd+sga_lb] (deletes 1 GRID_BAR, 1 Q8 quant(2048), 2 calls per layer!)
        out2: list[dict] = []
        i, n2 = 0, len(out)
        while i < n2:
            c_rgu = by_sym.get(out[i].get("symbol", ""))
            if (c_rgu and c_rgu.get("family") == "routed_bank_gate_up"
                    and c_rgu.get("amd_fused_staged_routing") is not None
                    and c_rgu.get("hidden_size") == 2048 and c_rgu.get("expert_rows") == 512
                    and c_rgu.get("routes") == 8):
                # Match: e_rgu, bar1, e_rd, e_sgu, bar2, e_sd, e_sga (explicit grid barriers or barrier_before)
                j = i + 1
                bar1_ev = None
                if j < n2 and _is_grid_barrier(out[j]):
                    bar1_ev = out[j]
                    j += 1
                e_rd = out[j] if j < n2 else None
                c_rd = by_sym.get(e_rd.get("symbol", "")) if e_rd else None
                j2 = j + 1
                while j2 < n2 and _is_local_barrier(out[j2]):
                    j2 += 1
                e_sgu = out[j2] if j2 < n2 else None
                c_sgu = by_sym.get(e_sgu.get("symbol", "")) if e_sgu else None
                j3 = j2 + 1
                has_bar2 = False
                if j3 < n2 and _is_grid_barrier(out[j3]):
                    has_bar2 = True
                    j3 += 1
                e_sd = out[j3] if j3 < n2 else None
                if e_sd and e_sd.get("barrier_before"):
                    has_bar2 = True
                c_sd = by_sym.get(e_sd.get("symbol", "")) if e_sd else None
                j4 = j3 + 1
                while j4 < n2 and _is_local_barrier(out[j4]):
                    j4 += 1
                e_sga = out[j4] if j4 < n2 else None
                c_sga = by_sym.get(e_sga.get("symbol", "")) if e_sga else None
                if (c_rd and c_sgu and c_sd and c_sga and has_bar2
                        and c_rd.get("family") == "routed_bank_down" and c_rd.get("cooperative")
                        and c_rd.get("hidden_size") == 512 and c_rd.get("expert_rows") == 2048 and c_rd.get("routes") == 8
                        and c_sgu.get("family") == "block_fp8" and c_sgu.get("amd_fused_shared_gate_up") is not None
                        and str(c_rgu["pointers"][0]) in str(c_sgu.get("value", ""))
                        and c_sd.get("family") == "block_fp8" and c_sd.get("weight_encoding") in ("Q4_K", "Q6_K")
                        and c_sd.get("k") == 512 and c_sd.get("local_n_capacity") == 32
                        and c_sga.get("family") == "elementwise" and c_sga.get("amd_fused_shared_gate_add") is not None
                        and c_sga["amd_fused_shared_gate_add"]["routed_down"] == c_rd["pointers"][4]):
                    p_rgu = _split_top_level_csv(c_rgu.get("signature", ""))
                    a_rgu = _split_top_level_csv(out[i].get("arguments", ""))
                    p_sgu = _split_top_level_csv(c_sgu.get("signature", ""))
                    a_sgu = _split_top_level_csv(e_sgu.get("arguments", ""))
                    p_sd = _split_top_level_csv(c_sd.get("signature", ""))
                    a_sd = _split_top_level_csv(e_sd.get("arguments", ""))
                    p_sga = _split_top_level_csv(c_sga.get("signature", ""))
                    a_sga = _split_top_level_csv(e_sga.get("arguments", ""))
                    if (len(p_rgu) == len(a_rgu) and len(p_sgu) == len(a_sgu)
                            and len(p_sd) == len(a_sd) and len(p_sga) == len(a_sga)):
                        mp1, ma1 = list(p_rgu), list(a_rgu)
                        for pn, ae in zip(p_sgu, a_sgu):
                            if pn not in mp1:
                                mp1.append(pn)
                                ma1.append(ae)
                        c_rgu["signature"] = ", ".join(mp1)
                        c_rgu["amd_fused_shared_gate_up"] = {
                            "gate_weight": c_sgu["weight"],
                            "up_weight": c_sgu["amd_fused_shared_gate_up"]["up_weight"],
                            "out_result": c_sgu["amd_fused_shared_gate_up"]["out_result"],
                        }
                        mp2, ma2 = list(p_sd), list(a_sd)
                        for pn, ae in zip(p_sga, a_sga):
                            if pn not in mp2:
                                mp2.append(pn)
                                ma2.append(ae)
                        c_sd["signature"] = ", ".join(mp2)
                        sga = c_sga["amd_fused_shared_gate_add"]
                        c_sd["amd_fused_shared_down_gate_add_lb"] = {
                            "x_src": sga["x_src"],
                            "gate_w": sga["gate_w"],
                            "routed_down": sga["routed_down"],
                            "out_result": sga["out_result"],
                        }
                        removed_syms.add(c_sgu["symbol"])
                        removed_syms.add(c_sga["symbol"])
                        out2.append({**out[i], "arguments": ", ".join(ma1)})
                        if bar1_ev is not None:
                            out2.append(bar1_ev)
                        out2.append(e_rd)
                        new_sd = {**e_sd, "arguments": ", ".join(ma2), "barrier_before": False}
                        out2.append(new_sd)
                        i = j4 + 1
                        continue
            out2.append(out[i])
            i += 1
        return out2

    new_dfs = []
    for df in local.get("device_functions") or ():
        if isinstance(df, dict):
            sched = df.get("schedule")
            if isinstance(sched, dict) and isinstance(sched.get("consumer_events"), list):
                new_dfs.append({**df, "schedule": {**sched, "consumer_events": _rewrite_events(sched["consumer_events"])}})
            elif isinstance(df.get("events"), list):
                new_dfs.append({**df, "events": _rewrite_events(df["events"])})
            else:
                new_dfs.append(df)
        else:
            new_dfs.append(df)
    if local.get("device_functions") is not None:
        local["device_functions"] = new_dfs
    # Pattern 7: Inter-layer hyper_inject (4 CTAs on row 0) -> amd_row0 (8-CTA) barrier -> hc_pre_norm (4 CTAs on row 0)
    row0_end_funcs: set[str] = set()
    row0_start_funcs: set[str] = set()
    for df in new_dfs:
        if not isinstance(df, dict):
            continue
        fname = df.get("function")
        sched = df.get("schedule")
        evs = sched.get("consumer_events") if isinstance(sched, dict) else df.get("events")
        if not fname or not isinstance(evs, list) or not evs:
            continue
        first_c = by_sym.get(evs[0].get("symbol", ""))
        if (first_c and first_c.get("family") == "hc_pre_norm" and first_c.get("chip_shared")
                and first_c.get("tokens") == 1 and first_c.get("hc_count") == 4
                and first_c.get("width") == 2048 and not first_c.get("residual")
                and len(evs) > 1 and _is_grid_barrier(evs[1])):
            row0_start_funcs.add(fname)
        last_c = by_sym.get(evs[-1].get("symbol", ""))
        if (last_c and last_c.get("family") == "hyper_inject"
                and last_c.get("tokens") == 1 and last_c.get("gates") == 4
                and last_c.get("width") == 2048):
            row0_end_funcs.add(fname)
            last_c["amd_row0_4cta"] = True
    if isinstance(local.get("entry_events"), list):
        ee = _rewrite_events(local["entry_events"])
        if row0_end_funcs:
            ee2: list[dict] = []
            for idx, ev in enumerate(ee):
                if (_is_grid_barrier(ev) and idx > 0 and idx + 1 < len(ee)
                        and ee[idx - 1].get("kind") == "function_call"
                        and ee[idx - 1].get("callee") in row0_end_funcs):
                    nxt = ee[idx + 1]
                    nxt_ok = False
                    if nxt.get("kind") == "function_call" and nxt.get("callee") in row0_start_funcs:
                        nxt_ok = True
                    else:
                        nc = by_sym.get(nxt.get("symbol", ""))
                        if (nc and nc.get("family") == "hc_pre_norm" and nc.get("chip_shared")
                                and nc.get("tokens") == 1 and nc.get("hc_count") == 4
                                and nc.get("width") == 2048 and not nc.get("residual")
                                and idx + 2 < len(ee) and _is_grid_barrier(ee[idx + 2])):
                            nxt_ok = True
                    if nxt_ok:
                        ee2.append({**ev, "scope": "amd_row0"})
                        continue
                ee2.append(ev)
            ee = ee2
        local["entry_events"] = ee
    local["render_calls"] = [by_sym[c["symbol"]] for c in calls if c["symbol"] not in removed_syms]


def prepare_tir_package(
    descriptor: dict[str, object], renderer_version: str
) -> dict[str, object]:
    """Render each namespace once for both the complete and split sources."""
    if not descriptor.get("programs"):
        return descriptor
    context = {
        **descriptor,
        "renderer_version": renderer_version,
        "entry_template": "entrypoints/call_graph.py.jinja",
    }
    registry = TritonTemplateRegistry()
    mesh_contexts = any("mesh_context" in program for program in descriptor["programs"])
    programs = []
    for program in descriptor["programs"]:
        if program.get("entry_alias") or program.get("rendered_source"):
            programs.append(program)
            continue
        if mesh_contexts:
            local = {**context, **program, **program.get("mesh_context", {}), "programs": ()}
        else:
            # Match the explicit namespace bindings in programs.py.jinja.
            inherited = ("symbol", "num_warps", "entry_events", "render_calls", "device_functions",
                         "signature", "signature_arguments", "typed_signature_arguments",
                         "scalar_arguments", "device_context_abi")
            local = {**context, "programs": (),
                     **{name: program[name] if name in program else context[name] for name in inherited},
                     "pipeline_schedule": program.get("pipeline_schedule"),
                     "unspecialized_pointer_arguments": program.get("unspecialized_pointer_arguments", ()),
                     "scoped_entry_arguments": program.get("scoped_entry_arguments", ()),
                     "entry_inline_function": program.get("entry_inline_function"),
                     "tasks_per_owner": program.get("tasks_per_owner", 1)}
        _fuse_amd_hc_program(local)
        programs.append({**program, "rendered_source": registry.render("module.py.jinja", local)})
    return {**descriptor, "programs": programs}


def render_tir_package(
    descriptor: dict[str, object], renderer_version: str
) -> str:
    context = {
        **descriptor,
        "renderer_version": renderer_version,
        "entry_template": "entrypoints/call_graph.py.jinja",
    }
    programs = descriptor.get('programs', ())
    if programs:
        # Each outlined entry has its own complete template namespace and
        # schedule transformations. Assembling already rendered namespaces
        # must not run those transformations again on the package descriptor.
        if any(not p.get('rendered_source') and not p.get('entry_alias') for p in programs):
            context['programs'] = prepare_tir_package(descriptor, renderer_version)['programs']
        source = TritonTemplateRegistry().render("programs.py.jinja", context)
    else:
        source = TritonTemplateRegistry().render("module.py.jinja", context)
    if descriptor.get("amd_uniform_parameters"):
        source = add_uniform_parameter_prologue(source, skipped_symbols(descriptor.get("render_calls") or ()))
    return source


def _expand_entry_events(
    module: IRModule,
    function_name: str,
    bindings: Mapping[str, Mapping[str, object]],
    encoded_calls: Mapping[str, list[dict[str, object]]],
    actual_by_formal: Mapping[str, str],
    active: tuple[str, ...],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
) -> list[dict[str, object]]:
    if function_name in active:
        raise CodegenError(
            "Recursive TIR source schedule: "
            + " -> ".join((*active, function_name))
        )
    binding = bindings[function_name]
    call_by_id = {
        str(value["call"]): value for value in encoded_calls[function_name]
    }
    synchronization_before = memory_barriers_for_function(
        module, function_name
    )
    result: list[dict[str, object]] = []
    for event in _execution_events(module, function_name, binding):
        if event["kind"] == "kernel_call":
            call = call_by_id[str(event["call"])]
            result.append(_kernel_source_event(
                call,
                actual_by_formal,
                storage_roots,
                descriptor_specs,
                (*call_path, str(event["call"])),
                memory_dependencies=synchronization_before.get(
                    str(event["call"]), ()
                ),
            ))
            continue
        if event["kind"] != "function_call":
            raise CodegenError(
                f"TIR function @{function_name} has unknown event "
                f"{event['kind']!r}."
            )
        callee = str(event["callee"])
        if callee not in bindings:
            raise CodegenError(
                f"TIR function @{function_name} calls unplanned @{callee}."
            )
        local_actuals = emit_function_call_arguments(module, binding, event, callee_binding=bindings[callee])
        callee_signature = bindings[callee]["signature"]
        if len(local_actuals) != len(callee_signature):
            raise CodegenError(
                f"TIR call {event['call']!r} does not match @{callee} signature."
            )
        callee_actuals = {
            str(formal): _substitute(actual, actual_by_formal)
            for formal, actual in zip(
                callee_signature, local_actuals, strict=True
            )
        }
        callee_storage_roots = function_call_storage_roots(
            binding,
            bindings[callee],
            event,
            storage_roots,
        )
        nested = _expand_entry_events(
            module,
            callee,
            bindings,
            encoded_calls,
            callee_actuals,
            (*active, function_name),
            callee_storage_roots,
            descriptor_specs,
            (*call_path, str(event["call"])),
        )
        dependencies = synchronization_before.get(str(event["call"]), ())
        if nested and dependencies:
            nested[0]["memory_dependencies"] = plain_package_value((
                *tuple(nested[0].get("memory_dependencies", ())),
                *dependencies,
            ))
            scope, axes = _merge_barrier_requirements(
                (
                    str(nested[0].get("barrier_scope", "block")),
                    tuple(nested[0].get("barrier_axis_group_axes", ())),
                ) if nested[0].get("barrier_before") else None,
                _dependency_barrier_requirement(dependencies),
            )
            nested[0]["barrier_before"] = True
            nested[0]["barrier_scope"] = scope
            nested[0]["barrier_axis_group_axes"] = axes
        for value in nested:
            value["call"] = f"{event['call']}::{value['call']}"
        result.extend(nested)
    return result


def _kernel_source_event(
    call: Mapping[str, object],
    actual_by_formal: Mapping[str, str],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
    *,
    memory_dependencies,
) -> dict[str, object]:
    if "trace_layer_actual" in call:
        from .programs.trace_config import LAYER_ARGUMENT
        actual_by_formal = {
            **actual_by_formal,
            LAYER_ARGUMENT: _substitute(str(call["trace_layer_actual"]), actual_by_formal),
        }
    descriptor_arguments = _instantiate_descriptor_requests(
        call, storage_roots, descriptor_specs, call_path
    )
    descriptor_parameters = tuple(call.get("descriptor_parameters", ()))
    pointer_argument_count = len(call["arguments"]) - len(
        descriptor_parameters
    )
    pointer_arguments = call["arguments"][:pointer_argument_count]
    dependencies = tuple(memory_dependencies)
    requirement = _dependency_barrier_requirement(
        dependencies,
        force_full_grid=call["execution_kind"] == "collective",
    )
    barrier_scope, barrier_axis_group_axes = (
        (None, ()) if requirement is None else requirement
    )
    return {
        "kind": "tir.kernel_call",
        "call": str(call["call"]),
        "family": str(call["family"]),
        "variant": str(call["variant"]),
        "execution_kind": str(call["execution_kind"]),
        "participation_active": str(call.get("participation_active", "True")),
        "barrier_before": (
            call["execution_kind"] == "collective" or bool(dependencies)
        ),
        "barrier_scope": barrier_scope,
        "barrier_axis_group_axes": barrier_axis_group_axes,
        "memory_dependencies": plain_package_value(dependencies),
        "symbol": str(call["symbol"]),
        "pipeline_channels": call.get("pipeline_channels", ()),
        # How many pipe iterations one invocation consumes; a counted
        # loop needs it to advance the stage's iteration base per trip.
        "pipeline_commits_per_invocation": call.get(
            "pipeline_commits_per_invocation", 0
        ),
        "pipeline_consumer_workspaces": call.get(
            "pipeline_consumer_workspaces", ()
        ),
        "pipeline_consumer_parameters": call.get(
            "pipeline_consumer_parameters", ()
        ),
        "pipeline_producer_parameters": call.get(
            "pipeline_producer_parameters", ()
        ),
        "pipeline_auxiliary_consumer": call.get(
            "pipeline_auxiliary_consumer"
        ),
        **({"whole_head_core_operands": {
            name: _substitute(value, actual_by_formal)
            for name, value in call["whole_head_core_operands"].items()
        }} if "whole_head_core_operands" in call else {}),
        "arguments": ", ".join((
            *(
                _substitute(value, actual_by_formal)
                for value in pointer_arguments
            ),
            *descriptor_arguments,
        )),
    }


def _dependency_barrier_requirement(
    dependencies,
    *,
    force_full_grid: bool = False,
) -> tuple[str, tuple[int, ...]] | None:
    dependencies = tuple(dependencies)
    # A device dependency outranks the collective promotion below: a chip-local
    # grid barrier orders nothing between chips.
    if any(str(value.get("scope", "grid")) == "device" for value in dependencies):
        return "device", ()
    if force_full_grid:
        return "grid", ()
    if not dependencies:
        return None
    grid_axes = []
    for dependency in dependencies:
        if str(dependency.get("scope", "grid")) != "grid":
            continue
        axes = tuple(int(value) for value in dependency.get("axis_group_axes", ()))
        if not axes:
            return "grid", ()
        grid_axes.extend(axes)
    if grid_axes:
        return "grid", tuple(sorted(set(grid_axes)))
    return "block", ()


def _merge_barrier_requirements(
    lhs: tuple[str, tuple[int, ...]] | None,
    rhs: tuple[str, tuple[int, ...]] | None,
) -> tuple[str, tuple[int, ...]]:
    if lhs is None:
        assert rhs is not None
        return rhs
    if rhs is None:
        return lhs
    if "device" in {lhs[0], rhs[0]}:
        return "device", ()
    if lhs[0] == "block":
        return rhs
    if rhs[0] == "block":
        return lhs
    if not lhs[1] or not rhs[1]:
        return "grid", ()
    return "grid", tuple(sorted(set((*lhs[1], *rhs[1]))))


def _device_window_storage(
    wrappers: list[dict[str, object]],
    root_binding: Mapping[str, object],
) -> str | None:
    """Return the pool a kernel reads through peer chips, if any.

    Remote reads address the peer's instance at this pool's own offsets, so the
    registered FlagCX symmetric window has to be the pool allocation itself.
    One window exists per process, so two pools read remotely cannot both be
    registered.
    """

    storages = {
        str(leaf["remote_window_pool"])
        for call in wrappers
        for leaf in (call, *call.get("leaves", ()))
        if "remote_window_pool" in leaf
    }
    if not storages:
        return None
    if len(storages) > 1:
        raise CodegenError(
            "One FlagCX symmetric window exists per process, but cross-chip "
            f"reads span memory spaces {sorted(storages)}."
        )
    storage = storages.pop()
    pools = {str(pool["storage"]): pool for pool in root_binding["pools"]}
    pool = pools.get(storage)
    if pool is None:
        raise CodegenError(
            f"Cross-chip reads target memory space {storage!r}, which the entry "
            "runtime binding does not allocate as a pool."
        )
    if int(pool.get("scope_count", 1)) != 1:
        raise CodegenError(
            f"Cross-chip reads require a chip-scoped pool, but {storage!r} is "
            f"replicated per {pool.get('scope')}."
        )
    return storage


def _attach_grid_barrier_axis_groups(
    entry_events: list[dict[str, object]],
    pipeline_schedule: Mapping[str, object] | None,
    mesh: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    """Validate axis-group barriers, attach symbols, and deduplicate globals."""

    event_lists = [entry_events]
    if pipeline_schedule is not None:
        event_lists = [
            pipeline_schedule["consumer_events"],
            pipeline_schedule["producer_events"],
            pipeline_schedule["auxiliary_events"],
        ]
        event_lists.extend(
            definition["schedule"][role]
            for definition in pipeline_schedule["device_functions"]
            for role in ("consumer_events", "producer_events", "auxiliary_events")
        )
    physical_axes = tuple(
        int(value["placement_axis"])
        for value in mesh.get("mesh_axes", ())
        if str(value["level"]) == "b"
    )
    hierarchy = tuple(int(value) for value in mesh.get("mesh_hierarchy", ()))
    axis_names = tuple(str(value) for value in mesh.get("mesh_axis_names", ()))
    groups: dict[tuple[int, ...], dict[str, object]] = {}
    seen_events: set[int] = set()
    for events in event_lists:
        for event in events:
            # consumer_events is also entry_events for a pipeline package.
            if id(event) in seen_events:
                continue
            seen_events.add(id(event))
            axes = tuple(int(value) for value in (
                event.get("axis_group_axes", ())
                if event.get("kind") == "barrier"
                else event.get("barrier_axis_group_axes", ())
            ))
            if not axes:
                continue
            if tuple(sorted(set(axes))) != axes:
                raise CodegenError(
                    f"Grid barrier axis-group axes must be sorted and unique: {axes}."
                )
            unknown = tuple(axis for axis in axes if axis not in physical_axes)
            if unknown:
                raise CodegenError(
                    f"Grid barrier axes {unknown} are not physical block axes "
                    f"of the launch mesh {physical_axes}."
                )
            if axes == physical_axes:
                axes = ()
                if event.get("kind") == "barrier":
                    event["axis_group_axes"] = ()
                else:
                    event["barrier_axis_group_axes"] = ()
                continue
            shape = tuple(hierarchy[axis] for axis in axes)
            key = "_".join(
                f"{axis}x{extent}"
                for axis, extent in zip(axes, shape, strict=True)
            )
            event["barrier_axis_group_key"] = key
            groups[axes] = {
                "key": key,
                "axis_names_repr": repr(tuple(axis_names[axis] for axis in axes)),
                "shape_repr": repr(shape),
                "axes": axes,
                "shape": shape,
            }
    return tuple(groups[axes] for axes in sorted(groups))


def _instantiate_descriptor_requests(
    call: Mapping[str, object],
    storage_roots: Mapping[str, tuple[str, int]],
    descriptor_specs: list[Mapping[str, object]],
    call_path: tuple[str, ...],
) -> tuple[str, ...]:
    requests = call.get("host_tensor_descriptor_requests", ())
    if not isinstance(requests, (tuple, list)):
        raise CodegenError(
            "TIR call host tensor descriptor requests must be a sequence."
        )
    result: list[str] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise CodegenError(
                "TIR call host tensor descriptor request must be a mapping."
            )
        parameter = str(request.get("parameter", ""))
        local_source = str(request.get("source", ""))
        try:
            root_source, root_offset = storage_roots[local_source]
        except KeyError as error:
            raise CodegenError(
                f"TIR descriptor parameter {parameter!r} cannot resolve local "
                f"storage source {local_source!r} to an entry ABI root."
            ) from error
        kind = str(request.get("kind", ""))
        name = _descriptor_instance_name(call_path, parameter)
        expected = (
            {
                "parameter", "source", "kind", "offset_bytes", "dtype",
                "shape", "strides", "block_shape", "source_shape_axes", "padding",
            }
            if kind == "single"
            else {
                "parameter", "source", "kind", "dtype", "block_shape",
                "padding", "swizzle_mode", "entry_size_bytes", "entries",
            }
            if kind == "table"
            else None
        )
        if expected is None:
            raise CodegenError(
                f"Automatically generated descriptor {parameter!r} has "
                f"unsupported kind {kind!r}."
            )
        fields = set(request)
        if "rebase_axis" in fields:
            expected = expected | {"rebase_axis"}
        if kind == "single" and request.get("storage") == "device":
            expected = expected | {"storage", "box_shape", "swizzle_mode"}
        if fields != expected:
            raise CodegenError(
                f"TIR descriptor request {parameter!r} fields differ: "
                f"missing={sorted(expected - fields)}, "
                f"unexpected={sorted(fields - expected)}."
            )
        if kind == "single":
            spec = {
                key: value
                for key, value in request.items()
                if key not in {"parameter", "source", "offset_bytes", "rebase_axis"}
            }
            spec.update({
                "name": name,
                "source": root_source,
                "offset_bytes": root_offset + int(request["offset_bytes"]),
            })
        else:
            entries = request["entries"]
            if not isinstance(entries, (tuple, list)) or not entries:
                raise CodegenError(
                    f"TIR descriptor table {parameter!r} requires entries."
                )
            rebased_entries = []
            for index, entry in enumerate(entries):
                if not isinstance(entry, Mapping):
                    raise CodegenError(
                        f"TIR descriptor table {parameter!r} entry {index} "
                        "must be a mapping."
                    )
                entry_expected = {
                    "offset_bytes", "shape", "strides", "source_shape_axes",
                }
                entry_view_fields = {"source", "block_shape", "swizzle_mode"}
                if set(entry) not in (entry_expected, entry_expected | entry_view_fields):
                    raise CodegenError(
                        f"TIR descriptor table {parameter!r} entry {index} "
                        "fields differ."
                    )
                entry = dict(entry)
                entry_offset = root_offset
                if "source" in entry:
                    local_entry_source = entry["source"]
                    try:
                        entry["source"], entry_offset = storage_roots[local_entry_source]
                    except KeyError as error:
                        raise CodegenError(
                            f"Tensor-map table {parameter!r} cannot resolve "
                            f"entry source {local_entry_source!r}."
                        ) from error
                entry["offset_bytes"] = entry_offset + int(entry["offset_bytes"])
                rebased_entries.append(entry)
            spec = {
                key: value
                for key, value in request.items()
                if key not in {"parameter", "source", "entries", "rebase_axis"}
            }
            spec.update({
                "name": name,
                "source": root_source,
                "entries": tuple(rebased_entries),
            })
        if isinstance(descriptor_specs, DescriptorResources):
            result.extend(descriptor_specs.bind(spec, request.get("rebase_axis")))
            continue
        if "rebase_axis" in request:
            raise CodegenError("Rebased descriptor calls require a DescriptorResources ABI.")
        # Legacy callers without an origin ABI can still intern exact views.
        identical = next((value for value in descriptor_specs if {
            key: item for key, item in value.items() if key != "name"
        } == {key: item for key, item in spec.items() if key != "name"}), None)
        if identical is not None:
            result.append(str(identical["name"]))
            continue
        if any(str(value.get("name", "")) == name for value in descriptor_specs):
            raise CodegenError(
                f"Duplicate instantiated host tensor descriptor {name!r}."
            )
        descriptor_specs.append(spec)
        result.append(name)
    return tuple(result)


def _descriptor_instance_name(
    call_path: tuple[str, ...], parameter: str
) -> str:
    raw = "__".join((*call_path, parameter))
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_").lower()
    if not stem:
        raise CodegenError("A host tensor descriptor requires a named call path.")
    if stem[0].isdigit():
        stem = f"call_{stem}"
    return f"_flagmega_{stem}_descriptor"


def _execution_events(module, function_name, binding):
    abi_events = binding["call_abi"]["events"]
    function = module.execution_function_map.get(function_name)
    if function is None:
        return tuple(abi_events)
    by_id = {str(value["call"]): value for value in abi_events}
    calls = execution_calls_of(function)
    if {call.call_id for call in calls} != set(by_id):
        raise CodegenError(
            f"ExecutionFunction @{function_name} call closure differs from its "
            "runtime binding ABI."
        )
    return tuple(by_id[call.call_id] for call in calls)


def _substitute(expression: str, values: Mapping[str, str]) -> str:
    if expression in values:
        return values[expression]
    names = tuple(sorted(values, key=len, reverse=True))
    if not names:
        return expression
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names))
        + r")(?![A-Za-z0-9_])"
    )
    return pattern.sub(lambda match: f"({values[match.group(1)]})", expression)


def _verify_package_call_closure(
    package_plan: Mapping[str, object],
    bindings: Mapping[str, Mapping[str, object]],
) -> None:
    raw_calls = package_plan.get("calls")
    if not isinstance(raw_calls, (tuple, list)):
        raise CodegenError("TIR package plan has no selected call closure.")
    planned = _call_closure(raw_calls, source="target package plan")
    actual = _call_closure(
        (
            call
            for binding in bindings.values()
            for call in binding["call_abi"]["kernel_calls"]
        ),
        source="bufferized function graph",
    )
    if planned != actual:
        raise CodegenError(
            "Target TIR package call closure differs from the bufferized "
            f"function graph: planned={planned}, actual={actual}."
        )


def _call_closure(values, *, source: str) -> dict[str, tuple[str, str]]:
    """Return an order-independent implementation closure keyed by call id.

    A module stores functions in structural order while the runtime binding
    walks them in call-graph order.  Neither ordering is an execution schedule;
    execution order lives in each function ABI.  Requiring those two incidental
    orders to agree made otherwise identical multi-function packages fail.
    """

    result: dict[str, tuple[str, str]] = {}
    for value in values:
        call = str(value["call"])
        implementation = (str(value["family"]), str(value["variant"]))
        if call in result:
            raise CodegenError(
                f"Duplicate TIR call id {call!r} in {source}."
            )
        result[call] = implementation
    return result


def _local_mesh(value: object = None) -> dict[str, object]:
    if value is None:
        return {
            "grid_mesh": None,
            "mesh_hierarchy": (),
            "mesh_axis_names": (),
            "mesh_levels": (),
            "mesh_axes": (),
            "mesh_rank": 0,
            "mesh_size": 1,
            "mesh_axis_sources": (),
            "mesh_coordinate_strides": (),
            "mesh_device_extent": 1,
            "mesh_node_extent": 1,
            "mesh_requires_device_dptr": False,
            "mesh_topology_repr": "{}",
            "mesh_axes_repr": "[]",
        }
    topology = _mesh_context(value)
    return {
        **topology,
        "grid_mesh": None,
        # An ordinary launch executes one logical owner.  Retain placement
        # coordinates for generated address/writer expressions but do not turn
        # their logical topology into a multi-CTA launch.
        "mesh_size": 1,
    }


def _mesh_context(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise CodegenError(
            "Cooperative TIR codegen requires grid_mesh metadata."
        )
    hierarchy = tuple(int(item) for item in value.get("hierarchy", ()))
    names = str(value.get("name", ""))
    levels = str(value.get("hierarchy_levels", ""))
    if not hierarchy or len(names) != len(hierarchy) or len(levels) != len(hierarchy):
        raise CodegenError(
            "Triton distributed codegen requires a non-empty placement whose "
            "axis names and hierarchy levels match its rank."
        )
    if any(item <= 0 for item in hierarchy):
        raise CodegenError("Triton grid-mesh dimensions must be positive.")
    if any(level not in {"c", "d", "b"} for level in levels):
        raise CodegenError("Triton grid-mesh levels must be drawn from c/d/b.")
    if "b" not in levels:
        raise CodegenError("Triton distributed launch has no physical block axis.")
    # ``c``/``d`` coordinates identify a device/node rank through FlagCX;
    # only ``b`` coordinates are materialized by the per-rank Triton grid.
    # Keep placement rank/order for address arithmetic while exposing the
    # canonical TLE names for runtime shard queries.
    axis_names = tuple(
        "device" if level == "c" else
        "node" if level == "d" else
        f"block_{name}"
        for name, level in zip(names, levels, strict=True)
    )
    if len({name for name, level in zip(axis_names, levels, strict=True) if level == "b"}) != levels.count("b"):
        raise CodegenError("Triton physical grid-mesh axis names must be unique.")
    physical_names = tuple(
        axis_names[index]
        for index, level in enumerate(levels)
        if level == "b"
    )
    device_extent = prod(
        hierarchy[index] for index, level in enumerate(levels) if level == "c"
    )
    node_extent = prod(
        hierarchy[index] for index, level in enumerate(levels) if level == "d"
    )
    topology: dict[str, object] = {}
    if node_extent > 1:
        topology["node"] = node_extent
    if device_extent > 1:
        topology["device"] = device_extent
    topology["block"] = [
        (axis_names[index], hierarchy[index])
        for index, level in enumerate(levels)
        if level == "b"
    ]
    mesh_axis_sources = tuple(
        "device" if level == "c" and hierarchy[index] > 1 else
        "node" if level == "d" and hierarchy[index] > 1 else
        None
        for index, level in enumerate(levels)
    )
    mesh_coordinate_strides = tuple(
        prod(
            hierarchy[next_index]
            for next_index in range(index + 1, len(hierarchy))
            if mesh_axis_sources[next_index] == mesh_axis_sources[index]
        )
        if mesh_axis_sources[index] is not None else 1
        for index in range(len(hierarchy))
    )
    axes = tuple(
        {
            "placement_axis": index,
            "name": name,
            "size": hierarchy[index],
            "level": levels[index],
        }
        for index, name in enumerate(axis_names)
    )
    return {
        "grid_mesh": {
            "hierarchy": list(hierarchy),
            "name": names,
            "hierarchy_levels": levels,
        },
        "mesh_hierarchy": hierarchy,
        "mesh_axis_names": axis_names,
        "mesh_levels": tuple(levels),
        "mesh_axes": axes,
        "mesh_rank": len(hierarchy),
        "mesh_size": prod(hierarchy),
        "mesh_axis_sources": mesh_axis_sources,
        "mesh_coordinate_strides": mesh_coordinate_strides,
        "mesh_device_extent": device_extent,
        "mesh_node_extent": node_extent,
        "mesh_requires_device_dptr": device_extent > 1 or node_extent > 1,
        "mesh_topology_repr": repr(topology),
        "mesh_axes_repr": repr([
            (axis_names[index], hierarchy[index])
            for index, level in enumerate(levels)
            if level == "b"
        ]),
    }


def _shared_template_context(
    calls: list[dict[str, object]],
) -> dict[str, object]:
    matrix_calls = [
        call for call in calls
        if call["family"] in {"block_fp8", "matmul_glu"}
    ]
    recurrent = next(
        (call for call in calls if call["family"] == "gdn_recurrent"),
        {},
    )
    elementwise = next(
        (call for call in calls if call["family"] == "elementwise"),
        {},
    )
    return {
        "shared_silu": any(
            call["family"] in {"gdn_convolution", "gdn_recurrent", "matmul_glu"}
            for call in calls
        ),
        "tn": max(
            (int(call.get("tile_n", 128)) for call in matrix_calls),
            default=128,
        ),
        "recurrent_value_tile": int(recurrent.get("value_tile", 4)),
        "gdn_helper_variant": recurrent.get("variant", "persistent"),
        "head_block": int(recurrent.get("head_block", 128)),
        "projection_tile": int(recurrent.get("projection_tile", 128)),
        "query_scale_repr": str(recurrent.get("query_scale", "1.0")),
        "elementwise_block": int(elementwise.get("tile", 256)),
        "elementwise_packed_axes": False,
        "fastest_axis_order": (),
        "padded_shape": (),
        "logical_strides": (),
        "logical_shape": (),
        "prefetch_slots": __import__("flagmega.codegen.triton.programs.pipeline_geometry", fromlist=["PREFETCH_PROGRESS_SLOTS"]).PREFETCH_PROGRESS_SLOTS,
    }


__all__ = [
    "TIR_PACKAGE_DESCRIPTOR_SCHEMA",
    "describe_tir_package",
    "render_tir_package",
]
