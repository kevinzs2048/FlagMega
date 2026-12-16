# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form execution programs from edited IR, before allocation and scheduling."""
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from math import prod

from flagmega.errors import IRVerificationError
from flagmega.ir import DistributedType, TupleType, local_tensor_type
from flagmega.ir.distributed_type import placement_from_data
from flagmega.ir.execution_mesh import (
    ExecutionMesh, ExecutionMeshKind, KernelProgramKind, effective_execution_mesh,
    node_execution_mesh, placement_for_execution_mesh,
)
from flagmega.passes.functions.graph import function_nodes
from flagmega.ir.launch_geometry import is_register_budget
from flagmega.ir.launch_recipe import TaskLaunchRecipe


def _tile_one_owner_programs(module, target, kernels):
    """Cut independent task programs before memory planning."""
    from flagmega.ir.program_execution import FunctionProgramExecution, ProgramExecution, ProgramInvocation
    from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call

    requests = module.metadata['kernel_program_partition']
    structured = 'kernel_program_execution' in module.metadata
    has_dependencies = any('depends_on' in req for req in requests)
    if has_dependencies and any(
            tuple(req.get('depends_on', (None,))) != (() if i == 0 else (requests[i - 1]['symbol'],))
            for i, req in enumerate(requests)):
        return module
    catalog = getattr(target, 'triton_implementation_model', None)
    catalog = catalog() if callable(catalog) else catalog
    if catalog is None:
        return module
    machine = getattr(target, 'machine', None)
    capability = getattr(machine, 'capability', None)
    topology = getattr(machine, 'topology', None)
    tasks = {}
    phased = False
    by_id = {node.id: node for node in kernels}
    vectorized = set()
    q8_requested = module.metadata.get('q8_schedule', {}).get('requested') == 'vectorized'
    for node in kernels:
        dispatch = kernel_dispatch_for_call(module, module.node_map[node.id])
        if dispatch is None or dispatch.microkernel is None:
            continue
        implementation = catalog.implementation(dispatch.microkernel.implementation)
        if implementation is None:
            continue
        q8_vectorized = q8_requested and dispatch.semantic_attrs.get('weight_encoding') == 'Q8_0'
        cut = implementation.plan_task_launch(
            semantic_attrs=dispatch.semantic_attrs, resolved_parameters=dispatch.resolved_parameters,
            result_type=node.type, input_types=tuple(module.node_map[value].type for value in node.inputs),
            capability=capability, topology=topology, requested_warps=node.metadata.get('kernel_num_warps'),
            q8_vectorized=q8_vectorized, workspaces=dispatch.workspaces,
        )
        if cut is not None and (cut.symbol_kind in ('recurrent', 'q8_prepare', 'router_logits')
                                or node.metadata.get('kernel_program_kind') in (None, 'ordinary')):
            tasks[node.id] = cut
            phased |= (implementation.facts.get('phased_whole_head') is True
                       or implementation.facts.get('phased_qsa') is True
                       or cut.symbol_kind in ('greedy_sample', 'ascend_greedy_sample'))
            if q8_vectorized:
                vectorized.add(node.id)
    if not tasks:
        return module

    programs = []
    replacements = {}
    vectorized_calls = []
    changed = False
    for request in requests:
        calls = tuple(request['calls'])
        tiled_calls = {
            call for call in calls if call in tasks and (
                tasks[call].symbol_kind in (
                    "ascend_rows", "ascend_greedy_sample", "rms_norm_rope", "gqa_split_kv", "qsa",
                ) and request["num_warps"] == 32 and getattr(target, "codegen_platform", None) == "ascend"
                or request["num_warps"] in (4, tasks[call].num_warps)
            )
        }
        base_grid = tuple(request.get('grid', ()))
        owner_count = base_grid[0] if len(base_grid) == 3 and base_grid[1:] == (1, 1) else 0
        if owner_count != 1:
            tiled_calls = {call for call in tiled_calls if tasks[call].symbol_kind in ('int8_gemv', 'nvfp4_gemv')}
        if ('tasks_per_owner' in request or 'launch_recipe' in request
                or not owner_count
                or request.get('requires_grid_wide_sync') is not None
                or not tiled_calls):
            programs.append(dict(request))
            continue
        mesh_fields = {}
        if 'execution_mesh' in request:
            mesh, placement = verify_program_mesh(module, request)
            if (mesh.kind is not ExecutionMeshKind.FIXED or mesh.fixed_size != owner_count
                    or mesh.mapping != 'row_major' or placement.physical_level_size('b') != owner_count):
                programs.append(dict(request))
                continue
            mesh_fields['program_kind'] = KernelProgramKind.ORDINARY.value
        changed = True
        first_part = len(programs)
        start = 0
        for index, call in enumerate(calls):
            if call not in tiled_calls:
                continue
            if start < index:
                programs.append(dict(request, symbol=f"{request['symbol']}_part_{start}", calls=calls[start:index]))
            cut = tasks[call]
            node = by_id[call]
            suffix = 'gemv' if cut.symbol_kind == 'prepared_gemv' else cut.symbol_kind
            symbol = f"{request['symbol']}_{suffix}_{index}"
            call_fields = dict(mesh_fields)
            if structured or cut.symbol_kind != 'gemv' or cut.requires_grid_wide_sync:
                call_fields['requires_grid_wide_sync'] = cut.requires_grid_wide_sync
            cap = cut.default_maxnreg
            if cut.symbol_kind == 'recurrent':
                symbol = node.metadata.get('kernel_program_symbol') or symbol
                cap = node.metadata.get('kernel_maxnreg', cap)
            elif cut.symbol_kind in ('greedy_sample', 'ascend_greedy_sample') and len(calls) == 1:
                symbol = request['symbol']
            compile_fields = {'maxnreg': cap} if cap is not None and 'maxnreg' not in request else {}
            programs.append(dict(request, symbol=symbol, calls=(call,),
                                 grid=(owner_count * cut.task_count, 1, 1), num_warps=cut.num_warps,
                                 tasks_per_owner=cut.task_count, **call_fields, **compile_fields))
            if call in vectorized:
                vectorized_calls.append(call)
            start = index + 1
        if start < len(calls):
            programs.append(dict(request, calls=calls[start:]))
        replacements[request['symbol']] = tuple(ProgramInvocation(p['symbol']) for p in programs[first_part:])
    if not changed:
        return module
    metadata = {**module.metadata, 'kernel_program_partition': programs}
    if structured:
        plan = ProgramExecution.from_data(metadata['kernel_program_execution'])
        functions = tuple(replace(function, steps=tuple(
            new_step for step in function.steps for new_step in (
                replacements.get(step.symbol, (step,)) if isinstance(step, ProgramInvocation) else (step,)
            ))) for function in plan.functions)
        metadata['kernel_program_execution'] = replace(plan, functions=functions).to_data()
    elif phased:
        # A serial root partition needs the structured ABI for phased device launches.
        for program in programs:
            program.pop('depends_on', None)
            program['function'] = module.entry
        steps = tuple(ProgramInvocation(program['symbol']) for program in programs)
        metadata['kernel_program_execution'] = ProgramExecution(
            module.entry, (FunctionProgramExecution(module.entry, steps),)
        ).to_data()
    else:
        for index, program in enumerate(programs):
            program['depends_on'] = () if index == 0 else (programs[index - 1]['symbol'],)
    if vectorized_calls:
        metadata["q8_schedule"] = {
            "requested": "vectorized", "resolved": "vectorized", "vectorized_calls": vectorized_calls,
        }
    return replace(module, metadata=metadata)


def selected_task_recipe(node):
    return task_recipe(node.attrs.get('parameters', {}), node.type, node_id=node.id)


def task_recipe(parameters, result_type, *, node_id=None):
    mapping = parameters.get('task_mapping')
    if mapping is None:
        return None
    # Implementations may own an explicit task domain independently of the
    # public tensor representation (for example scalar rows of packed GEMV).
    if isinstance(mapping, Mapping) and 'work_size' in mapping:
        return TaskLaunchRecipe.from_data(mapping)
    if (not isinstance(mapping, Mapping) or set(mapping) != {'schema', 'program_kind', 'max_ctas', 'ctas_per_sm'}
            or mapping.get('schema') != 'flagmega.independent-linear-tiles/v1'):
        raise IRVerificationError('Selected task mapping has an unsupported contract.', node_id=node_id)
    tensor = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if any(not dim.is_fixed for dim in tensor.shape):
        raise IRVerificationError('Selected linear tiles require statically bounded task coverage.', node_id=node_id)
    from flagmega.codegen.triton.abi.vectorization import elementwise_work_size
    work_size = elementwise_work_size(tensor, parameters['vector_schedule']['contract'])
    tile = parameters['vector_schedule']['physical']['elements_per_program']
    return TaskLaunchRecipe(work_size, tile, mapping['program_kind'], mapping['max_ctas'], mapping['ctas_per_sm'])


def _region_members(module, node, kernels):
    if node.id in kernels:
        return (kernels[node.id],)
    callee = module.function_map.get(str(node.attrs.get('callee', '')))
    if callee is None:
        return ()
    return tuple(member for child in function_nodes(module, callee)
                 if child.op in {'tir.call', 'control.for'}
                 for member in _region_members(module, child, kernels))


def _execution_policy(module, node, default):
    mesh = effective_execution_mesh(module, node) or default
    if node_execution_mesh(node) is None and mesh.kind is ExecutionMeshKind.FIXED:
        # Boundary planners can introduce a selected kernel in a different
        # owner domain without a user policy annotation. Its typed result
        # fixes those owners; a module default is only an inherited choice.
        def result_placements(value):
            if isinstance(value, DistributedType):
                return (value.placement,)
            if isinstance(value, TupleType):
                return tuple(p for field in value.fields for p in result_placements(field))
            return ()
        placements = result_placements(node.type)
        if placements and all(p == placements[0] for p in placements):
            shape = tuple(size for size, level in zip(placements[0].hierarchy,
                          placements[0].hierarchy_levels, strict=True) if level == 'b') or (1,)
            if mesh.shape != shape:
                mesh = ExecutionMesh.fixed(shape)
    kind = KernelProgramKind(node.metadata.get('kernel_program_kind', module.metadata.get('kernel_program_kind',
        'ordinary' if mesh.kind is ExecutionMeshKind.DYNAMIC else 'persistent')))
    from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call
    dispatch = kernel_dispatch_for_call(module, node)
    parameters = dispatch.parameters if dispatch is not None else node.attrs.get('parameters', {})
    standalone_geometry = (
        (
            parameters.get('family') == 'routed_bank_gate_up'
            and mesh.kind is ExecutionMeshKind.DYNAMIC
        )
        or parameters.get('family') in ('swiglu_block_scaled_matmul', 'gated_residual_inject')
        or parameters.get('persistent_grid', False)
    )
    phased_qsa = dispatch is not None and dispatch.facts.get('phased_qsa') is True
    default_warps = parameters.get('compute_num_warps') if standalone_geometry or phased_qsa else None
    warps = node.metadata.get('kernel_num_warps', default_warps)
    if warps is not None and (type(warps) is not int or warps not in (1, 2, 4, 8, 16, 32)):
        raise IRVerificationError('kernel_num_warps must be a supported positive power of two.',
                                  stage=module.stage, node_id=node.id)
    # Task-cut register caps apply after grouping. The direct bank kernel
    # already has an independent program when its execution policy is formed.
    default_maxnreg = dispatch.facts.get('default_maxnreg') if standalone_geometry and dispatch is not None else None
    maxnreg = node.metadata.get('kernel_maxnreg', default_maxnreg)
    if maxnreg is not None and not is_register_budget(maxnreg):
        raise IRVerificationError('kernel_maxnreg must be 255 or a multiple of eight in [8, 256].',
                                  stage=module.stage, node_id=node.id)
    if parameters.get('variant') == 'warp_row_v1':
        if mesh.kind is not ExecutionMeshKind.DYNAMIC or kind is not KernelProgramKind.ORDINARY:
            raise IRVerificationError('warp_row_v1 requires an ordinary dynamic execution mesh.',
                                      stage=module.stage, node_id=node.id)
        return mesh, kind, parameters['num_warps'], parameters['maxnreg'], None, False
    geometry = parameters.get('program_grid')
    if geometry is not None:
        geometry = tuple(geometry)
        expected = (*mesh.shape, *(1 for _ in range(3 - len(mesh.shape)))) if mesh.kind is ExecutionMeshKind.FIXED else ()
        if (len(geometry) != 3 or any(type(v) is not int or v <= 0 for v in geometry)
                or geometry != expected or parameters.get('program_owner_mapping') != 'x-fast'):
            raise IRVerificationError('Explicit fixed grid differs from its declared physical mesh/mapping.',
                                      stage=module.stage, node_id=node.id)
    from flagmega.codegen.triton.renderers.moe.routed import NATIVE_FAMILIES, launch_grid
    family = dispatch.microkernel.family if dispatch is not None and dispatch.microkernel is not None else None
    if family in NATIVE_FAMILIES:
        return mesh, KernelProgramKind.ORDINARY, 4, None, launch_grid(family, dispatch, node, module.node_map), None
    static_shared = node.metadata.get("kernel_enable_static_shared")
    from flagmega.codegen.triton.renderers.quantized.iq4_q8_sm120 import ORDINARY_VARIANTS
    if parameters.get("variant") in ORDINARY_VARIANTS:
        warps = parameters["num_warps"] if warps is None else warps
        maxnreg = parameters["maxnreg"] if maxnreg is None else maxnreg
        static_shared = parameters["enable_static_shared"] if static_shared is None else static_shared
    if static_shared is not None and type(static_shared) is not bool:
        raise IRVerificationError("kernel_enable_static_shared must be a strict bool.", node_id=node.id)
    return mesh, kind, warps, maxnreg, geometry, static_shared


def _isolated_native(node):
    from flagmega.codegen.triton.renderers.moe.routed import NATIVE_FAMILIES
    from flagmega.codegen.triton.candidates.recurrent.gdn_sm120 import VARIANTS
    from flagmega.codegen.triton.renderers.norm.norm_q8_sm120_metadata import native_norm_entry

    parameters = node.attrs.get("parameters", {})
    return (parameters.get("variant") in (*VARIANTS, "sm120_two_pass")
            or parameters.get("family") in {"gqa_decode_attn", "gdn_fused_q8", "paged_attention_split"}
            or parameters.get("family") in NATIVE_FAMILIES
            or native_norm_entry(parameters) is not None)


def _has_tiled_weight_only_gemv(module, members):
    from flagmega.codegen.triton.programs.kernel_programs import int8_gemv_task_geometry, nvfp4_gemv_task_geometry
    from flagmega.ir import VectorType

    for node in members:
        parameters = node.attrs.get("parameters", {})
        nvfp4 = parameters.get("nvfp4_gemv", False)
        if not nvfp4 and not parameters.get("int8_chunk_k"):
            continue
        value = module.node_map[node.inputs[0]].type
        source = local_tensor_type(value) if isinstance(value, DistributedType) else value
        output = local_tensor_type(node.type) if isinstance(node.type, DistributedType) else node.type
        owners = node.type.placement.physical_level_size('b') if isinstance(node.type, DistributedType) else 1
        if not all(dim.is_fixed for dim in (*source.shape, *output.shape)):
            continue
        lanes = output.dtype.lanes if isinstance(output.dtype, VectorType) else ()
        rows, width = (dim.fixed_value for dim in output.shape)
        k, width = source.shape[-1].fixed_value, width * prod(lanes)
        if (nvfp4_gemv_task_geometry(rows, width, k) if nvfp4
                else int8_gemv_task_geometry(rows, width, k, owners,
                                             shape_tuning=parameters.get("int8_shape_tuning", False),
                                             reuse_rows=parameters.get("int8_reuse_rows", False))):
            return True
    return False


def _root_unit(module, node, kernels, default, function_name=None, *, structured=False):
    if node.id in kernels:
        return node.id, _execution_policy(module, node, default), (kernels[node.id],)
    if node.op not in {'tir.call', 'control.for'}:
        return None
    members = _region_members(module, node, kernels)
    if not members:
        raise IRVerificationError('Execution region has no selected call closure.', stage=module.stage, node_id=node.id)
    policies = tuple(_execution_policy(module, member, default) for member in members)
    first = policies[0]
    explicit = node_execution_mesh(node)
    if explicit is not None and any(explicit != policy[0] for policy in policies):
        raise IRVerificationError('Execution region policy differs from its call closure; replan distribution.',
                                  stage=module.stage, node_id=node.id)
    if (structured or first[0].fusion_key is None or any(policy != first for policy in policies[1:])
            or _has_tiled_weight_only_gemv(module, members)
            or any(_isolated_native(member) for member in members)):
        from flagmega.ir.program_execution import CallInvocation, loop_invocation
        return (loop_invocation(module, node) if node.op == 'control.for'
                else CallInvocation(node.id, str(node.attrs['callee'])))
    # Match the typed For identity used by describe_function_schedule. Preserve
    # the complete region, its backedge and its invocation count; no unrolling.
    identity = f'{function_name or module.entry}.{node.id}_iv' if node.op == 'control.for' else node.id
    return identity, first, members


# These Ascend templates use vector operations and no workspace.
_ASCEND_SIBLING_KERNELS = {
    ("norm_stats", "local"), ("norm_apply", "local"), ("rms_norm", "local"), ("dense_matmul", "warp_gemv"),
}
_ASCEND_SIBLING_OPERAND_BYTES = 48 * 1024


def _ascend_sibling_accesses(module, node, function):
    from flagmega.ir import TensorType, kernel_dispatch_for_call
    from flagmega.ir.ops.core import tensor_nbytes

    dispatch = kernel_dispatch_for_call(module, node)
    if dispatch is None or dispatch.microkernel is None:
        return None
    kernel = dispatch.microkernel
    if ((kernel.family, kernel.variant) not in _ASCEND_SIBLING_KERNELS
            or dispatch.effect_kind != "pure" or not node.effect.is_pure
            or dispatch.workspaces or dispatch.shared_workspace_buffers
            or dispatch.inplace_alias_candidates is None
            or dispatch.resolved_facts.get("internal_grid_barriers") or kernel.requires
            or node.attrs.get("pre_ops") or node.attrs.get("post_ops")):
        return None

    operands = dict(zip(dispatch.arguments, node.inputs, strict=True))
    if not set(dispatch.reads).issubset(operands) or dispatch.writes != dispatch.outputs:
        return None

    # Short-lived input or output allocations can reuse the same pool offset
    # across the two calls, which would require a barrier between them.
    persistent = set(function.parameters) | set(function.outputs)
    if node.id not in persistent:
        return None

    @cache
    def roots(value):
        source = module.node_map[value]
        producer = kernel_dispatch_for_call(module, source)
        if producer is not None:
            if source.id not in persistent or producer.inplace_alias_candidates is None:
                return None
            arguments = dict(zip(producer.arguments, source.inputs, strict=True))
            inherited = [roots(arguments[alias.input]) for alias in producer.inplace_alias_candidates]
        elif source.op in {"distributed.sharded_view", "tir.buffer_view", "builtin.get_item"}:
            inherited = [roots(value) for value in source.inputs]
        elif source.id in persistent or source.metadata.get("constant_recipe"):
            inherited = []
        else:
            return None
        if any(root is None for root in inherited):
            return None
        return {value}.union(*inherited)

    reads = [roots(operands[name]) for name in dispatch.reads]
    writes = [roots(node.id)]
    if any(root is None for root in (*reads, *writes)):
        return None

    size = 0
    for value in (node, *(module.node_map[item] for item in node.inputs)):
        tensor = local_tensor_type(value.type) if isinstance(value.type, DistributedType) else value.type
        nbytes = tensor_nbytes(tensor) if isinstance(tensor, TensorType) else None
        if nbytes is None:
            return None
        size += nbytes
    parameters = dispatch.resolved_parameters
    if parameters.get("persistent_ascend") or "ascend_npu_options" in parameters:
        return None
    tasks = 1
    if (kernel.family, kernel.variant) == ("dense_matmul", "warp_gemv"):
        result = local_tensor_type(node.type) if isinstance(node.type, DistributedType) else node.type
        tasks, tail = divmod(result.shape[-1].fixed_value, parameters["tile_n"])
        if not tasks or tail:
            return None
    from flagmega.codegen.triton.programs.kernel_programs import ascend_program_options
    options = ascend_program_options("ascend", ({"parameters": parameters},))
    return set().union(*reads), set().union(*writes), size, tasks, options


def ascend_sibling_tasks(module, calls, function):
    """Prove the two calls have independent storage and matching launch options."""
    if len(calls) != 2:
        return None
    a, b = (_ascend_sibling_accesses(module, module.node_map[call], function) for call in calls)
    if a is None or b is None:
        return None
    reads_a, writes_a, bytes_a, tasks_a, options_a = a
    reads_b, writes_b, bytes_b, tasks_b, options_b = b
    if (bytes_a + bytes_b > _ASCEND_SIBLING_OPERAND_BYTES or options_a != options_b
            or writes_a & (reads_b | writes_b) or writes_b & reads_a):
        return None
    return tasks_a, tasks_b


def _merge_ascend_siblings(module):
    """Pair adjacent independent calls before the buffer planner assigns storage."""
    from flagmega.ir.program_execution import ProgramExecution, ProgramInvocation

    requests = {request["symbol"]: request for request in module.metadata["kernel_program_partition"]}
    execution = ProgramExecution.from_data(module.metadata["kernel_program_execution"])
    merged = {}

    def can_merge(request, tasks):
        mesh = request["execution_mesh"]
        return (len(request["calls"]) == 1 and request["program_kind"] == "ordinary"
                and tuple(request["grid"]) == (tasks, 1, 1) and mesh["kind"] == "fixed"
                and mesh["mapping"] == "row_major" and tuple(mesh["shape"]) == (1,)
                and "launch_recipe" not in request and not request.get("requires_grid_wide_sync")
                and request.get("tasks_per_owner", 1) == tasks)

    def compatible(first, second):
        if len(first["calls"]) != 1 or len(second["calls"]) != 1:
            return None
        settings = ("num_warps", "maxnreg", "enable_static_shared", "execution_mesh", "data_placement")
        if any(first.get(key) != second.get(key) for key in settings):
            return None
        tasks = ascend_sibling_tasks(module, (*first["calls"], *second["calls"]),
                                     module.function_map[first["function"]])
        if tasks is None or not (can_merge(first, tasks[0]) and can_merge(second, tasks[1])):
            return None
        return max(tasks)

    functions = []
    for function in execution.functions:
        steps = []
        for step in function.steps:
            if (steps and isinstance(steps[-1], ProgramInvocation) and isinstance(step, ProgramInvocation)
                    and steps[-1].symbol not in merged):
                first, second = requests[steps[-1].symbol], requests[step.symbol]
                tasks = compatible(first, second)
                if tasks is not None:
                    merged[first["symbol"]] = {**first, "calls": (*first["calls"], *second["calls"]),
                                               "grid": (tasks, 1, 1), "requires_grid_wide_sync": False}
                    if tasks > 1:
                        merged[first["symbol"]]["tasks_per_owner"] = tasks
                    del requests[second["symbol"]]
                    continue
            steps.append(step)
        functions.append(replace(function, steps=tuple(steps)))
    if not merged:
        return module
    requests.update(merged)
    return replace(module, metadata={**module.metadata, "kernel_program_partition": tuple(requests.values()),
                                    "kernel_program_execution": replace(execution, functions=tuple(functions)).to_data()})


def plan_execution_programs(module, target, kernels):
    """Keep legacy uniform search, applying explicit execution edits as cuts.

    Requests are attached before buffer planning so memory lifetimes and
    synchronization see the same launch boundaries as the renderer.
    """
    if 'kernel_program_partition' in module.metadata:
        return _tile_one_owner_programs(module, target, kernels)
    ordinary_decode = getattr(target, "ordinary_decode", False)
    isolated = {node.id for node in kernels if _isolated_native(node)}
    if not ordinary_decode and not isolated and not any(effective_execution_mesh(module, node) is not None for node in module.nodes):
        return module
    launch = module.metadata.get('launch_contract', {})
    data = launch.get('grid_mesh')
    if data is None and ordinary_decode:
        data = target.distributed_placements(module)[0].to_data()
    if data is None and isolated:
        placements = {node.type.fields[0].placement for node in kernels if node.id in isolated}
        if len(placements) == 1:
            data = next(iter(placements)).to_data()
    if not isinstance(data, Mapping):
        raise IRVerificationError('Execution mesh edits require a selected data placement.', stage=module.stage)
    placement = placement_from_data(data)
    default = ExecutionMesh.fixed(tuple(size for size, level in zip(
        placement.hierarchy, placement.hierarchy_levels, strict=True) if level == 'b') or (1,))
    by_id = {node.id: node for node in kernels}
    from flagmega.ir.program_execution import (
        CallInvocation, LoopInvocation, ProgramInvocation, FunctionProgramExecution, ProgramExecution,
    )
    programs = []
    functions, active = {}, set()
    structured = ordinary_decode or bool(isolated)

    def emit_group(function, group):
        mesh, nodes = group['mesh'], group['nodes']
        domain = placement_for_execution_mesh(placement, mesh)
        defaults = nodes[0].attrs["parameters"] if nodes[0].id in isolated else {}
        warps = group['key'][2] or defaults.get("num_warps") or target.plan_launch(module, nodes)['num_warps']
        recipe = selected_task_recipe(nodes[0]) if mesh.kind is ExecutionMeshKind.DYNAMIC else None
        symbol = f'flagmega_{module.entry}_program_{len(programs)}'
        maxnreg = group['key'][3]
        if maxnreg is None and mesh.kind is ExecutionMeshKind.DYNAMIC and len(nodes) == 1:
            if nodes[0].op == 'tir.kernel':
                maxnreg = nodes[0].attrs.get('parameters', {}).get('maxnreg')
            else:
                from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call
                dispatch = kernel_dispatch_for_call(module, nodes[0])
                if dispatch is not None:
                    maxnreg = dispatch.resolved_parameters.get('maxnreg')
        programs.append({
            'symbol': symbol,
            'function': function,
            'calls': tuple(group['calls']),
            'num_warps': warps,
            'grid': recipe.grid_upper_bound if recipe else group['key'][4] or (domain.physical_level_size('b'), 1, 1),
            'execution_mesh': mesh.to_data(),
            'program_kind': group['kind'].value,
            'data_placement': domain.to_data(),
            **({'maxnreg': maxnreg} if maxnreg is not None else {}),
            **({'launch_recipe': recipe.to_data()} if recipe is not None else {}),
            **({'enable_static_shared': group['key'][5]} if group['key'][5] is not None else {}),
        })
        return ProgramInvocation(symbol)

    def plan_function(name):
        nonlocal structured
        if name in active:
            raise IRVerificationError('Structured execution cannot plan recursive functions.', stage=module.stage)
        if name in functions:
            return
        active.add(name)
        functions[name] = None
        steps, group = [], None
        for node in function_nodes(module, module.function_map[name]):
            unit = _root_unit(module, node, by_id, default, name, structured=ordinary_decode)
            if unit is None:
                continue
            if isinstance(unit, (LoopInvocation, CallInvocation)):
                structured = True
                if group is not None:
                    steps.append(emit_group(name, group))
                    group = None
                steps.append(unit)
                plan_function(unit.callee)
                continue
            identity, (mesh, kind, requested_warps, maxnreg, geometry, static_shared), members = unit
            if ordinary_decode or identity in isolated:
                kind = KernelProgramKind.ORDINARY
            # Native phase entries and independent tiles own their launches.
            # Compatible fixed single-CTA calls can share the entry launch.
            single_cta_entry = (ordinary_decode and target.codegen_platform != "ascend"
                                and name == module.entry and identity not in isolated
                                and mesh.fixed_size == 1 and geometry in (None, (1, 1, 1)))
            if single_cta_entry:
                geometry = (1, 1, 1)
                requested_warps = requested_warps or target.plan_launch(module, members)['num_warps']
            key = (mesh.fusion_key, kind, requested_warps, maxnreg, geometry, static_shared,
                   identity if (ordinary_decode and not single_cta_entry) or identity in isolated else None)
            if group is None or mesh.fusion_key is None or group['key'] != key:
                if group is not None:
                    steps.append(emit_group(name, group))
                group = {'key': key, 'mesh': mesh, 'kind': kind, 'nodes': [], 'calls': []}
            group['nodes'].extend(members)
            group['calls'].append(identity)
        if group is not None:
            steps.append(emit_group(name, group))
        functions[name] = FunctionProgramExecution(name, tuple(steps))
        active.remove(name)

    plan_function(module.entry)
    if not programs:
        raise IRVerificationError('Execution mesh edits produced no executable programs.', stage=module.stage)
    if not structured and len(programs) > 1:
        from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call

        # Each launch needs its own transfer arena and the host publication
        # checks when selected pipeline calls span a partitioned entry.
        structured = any(
            dispatch is not None and dispatch.microkernel is not None and dispatch.microkernel.transfer_pipeline is not None
            for node in kernels
            for dispatch in (kernel_dispatch_for_call(module, module.node_map[node.id]),)
        )
    metadata = {**module.metadata, 'kernel_program_partition': programs}
    if (getattr(target, 'codegen_architecture', None) == 'sm120'
            and metadata.get('expert_bank', {}).get('nvfp4') is not None):
        metadata.update(nvfp4_expert_cache=True, nvfp4_routed_full_k=True)
    if ordinary_decode:
        metadata['sm120_ordinary_decode'] = True
    if launch.get('grid_mesh') is None and (ordinary_decode or isolated):
        metadata['launch_contract'] = {**launch, 'grid_mesh': data}
    if structured:
        metadata['kernel_program_execution'] = ProgramExecution(module.entry, tuple(functions.values())).to_data()
    else:
        # Uniform fixed regions retain their existing flat invocation ABI.
        metadata['kernel_program_partition'] = [{k: v for k, v in p.items() if k != 'function'} for p in programs]
    module = _tile_one_owner_programs(replace(module, metadata=metadata), target, kernels)
    if ordinary_decode and target.codegen_platform == "ascend" and target.codegen_architecture == "c220":
        module = _merge_ascend_siblings(module)
    return module


def verify_program_mesh(module, request):
    """A request cannot merge dynamic calls or reinterpret stale owner types."""
    from flagmega.codegen.triton.renderers.attention.paged_attention_mesh import ATTENTION_HEADS, ATTENTION_MESH
    from flagmega.ir.execution_mesh import execution_mesh
    mesh = execution_mesh(request['execution_mesh'])
    domain = placement_from_data(request['data_placement'])
    if mesh.kind is ExecutionMeshKind.DYNAMIC and len(request['calls']) != 1:
        raise IRVerificationError('Dynamic programs never fuse with other kernel calls.', stage=module.stage)
    if 'launch_recipe' in request:
        recipe = TaskLaunchRecipe.from_data(request['launch_recipe'])
        if (
                mesh.kind is not ExecutionMeshKind.DYNAMIC or recipe.program_kind.value != request['program_kind']
                or tuple(request.get('grid', ())) != recipe.grid_upper_bound
                or domain.physical_level_size('b') != 1):
            raise IRVerificationError('Dynamic launch recipe differs from its program/data contract.', stage=module.stage)
    # The attention program adds a task axis to the execution mesh while
    # its callees and allocated data retain the original context owners.
    owner_mesh = mesh
    if mesh == ATTENTION_MESH and request.get("tasks_per_owner") == ATTENTION_HEADS:
        owner_mesh = ExecutionMesh.fixed(mesh.shape[:-1], axes=mesh.axes[:-1])
    if mesh.kind is ExecutionMeshKind.FIXED and domain.physical_level_size('b') != owner_mesh.fixed_size:
        raise IRVerificationError('Program data mapping differs from its fixed execution mesh.', stage=module.stage)

    def placements(value):
        if isinstance(value, DistributedType):
            return (value.placement,)
        if isinstance(value, TupleType):
            return tuple(p for field in value.fields for p in placements(field))
        return ()

    if mesh.kind is ExecutionMeshKind.FIXED and mesh.mapping == 'x-fast':
        expected = (*mesh.shape, *(1 for _ in range(3-len(mesh.shape))))
        if not 1 <= len(mesh.shape) <= 3 or tuple(request.get('grid', ())) != expected:
            raise IRVerificationError('x-fast program grid differs from its fixed mesh.',stage=module.stage)
    function_name = request.get('function', module.entry)
    if function_name not in module.function_map:
        raise IRVerificationError('Execution program references an unknown function scope.', stage=module.stage)
    owned = function_nodes(module, module.function_map[function_name])
    owned_ids = {n.id for n in owned}
    for call in request['calls']:
        node = module.node_map.get(call)
        if node is None:
            node = next((n for n in owned
                         if n.op == 'control.for' and call == f'{function_name}.{n.id}_iv'), None)
        if node is None or node.id not in owned_ids:
            raise IRVerificationError('Execution program references an unknown scoped call.', stage=module.stage)
        explicit = node_execution_mesh(node)
        if explicit is not None and explicit != owner_mesh:
            raise IRVerificationError('Program mesh differs from its call policy; resume before distribution.',
                                      stage=module.stage, node_id=call)
        kind = node.metadata.get('kernel_program_kind')
        if kind is not None and kind != request['program_kind']:
            raise IRVerificationError('Program kind differs from its explicit call policy.', stage=module.stage, node_id=call)
        if any(p != domain for p in placements(node.type)):
            raise IRVerificationError('Program owner ABI is stale; resume before distribution and allocation.',
                                      stage=module.stage, node_id=call)
    return mesh, domain
