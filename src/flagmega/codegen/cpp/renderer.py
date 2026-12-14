# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render a bufferized TIR call graph as a C++ FTT package.

The descriptor this consumes is the same one ``codegen/triton`` builds: the
buffer plan, the call ABI, the index/predicate algebra and the event schedule
are all language-neutral facts about the artifact. Only the emission differs.
Reusing the descriptor is deliberate -- a second derivation of the same
addresses would be a second thing to keep correct.

What this renderer does *not* do is fall back to Triton for a kernel it cannot
emit. A package is entirely C++ or entirely Triton; a kernel family without a
C++ template raises, so an unsupported model fails at compile time rather than
silently producing a mixed package nobody asked for.
"""

from __future__ import annotations

from collections.abc import Mapping
import ast
import re
import os
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.codegen.cpp.templates import (
    CppKernelTemplateSpec,
    CppTemplateRegistry,
)
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, verify_buffer_plan, verify_module

if TYPE_CHECKING:
    from flagmega.diagnostics import Dumper


CPP_RENDERER_VERSION = "flagmega-cpp-renderer/v3"

CPP_PACKAGE_DESCRIPTOR_SCHEMA = "flagmega.cpp-package-descriptor/v1"

# Threads per CTA for a generated C++ entry.
#
# The Triton backend derives its block size from `num_warps`, which the
# autotuner owns. A C++ kernel has no autotuner, so the block size is part of
# the generated source and must be stated here.
#
# 1024 = 16 physical warps x 64 lanes. The shared descriptor's `num_warps`
# describes the Triton launch; the C++ host shim uses CPP_BLOCK_THREADS.
# Measured on BI-V150 with the 28-layer Qwen3-1.7B batch-1 decode model
# (median of 5 reps x 32 tokens at a fixed 128-token context, eager):
#
#     256 threads   96.6 ms/token
#     512 threads   73.7
#    1024 threads   73.7
#    2048 threads   78.7
#    4096 threads   launch rejected (invalid configuration)
#
# So this saturates at 512 and regresses past 1024; the device's advertised
# 4096 max threads/block is not launchable for a kernel with this register
# footprint. Decode at batch 1 is memory-bound, which is why the curve is flat
# between 512 and 1024 rather than scaling.
#
# Re-confirmed 2026-10-13 with the SME staging path enabled: 2048 still fails
# the launch outright (backend error 1), so this is not a limit the SME work
# relaxed. Wider CTAs would help the staging engine -- at 16 CTAs it measures
# 628 GB/s with 12 warps of a 1024-thread block against 669 with 32 warps of a
# 4096-thread block -- but the register footprint, not the thread count, is
# what the driver rejects, and cutting registers means giving up the in-flight
# depth the vector path depends on. `FLAGMEGA_CPP_BLOCK_THREADS` overrides it
# for re-measurement if that footprint ever shrinks.
CPP_BLOCK_THREADS = 1024

# Independent K-walk depth for the vectorized (tiled) GEMV path: how many K
# groups one thread keeps in flight at once.
#
# Separate from `k_streams`, which is tuned for the scalar walk where a stream
# is one 2-byte load. In the tiled path a stream is three 16-byte loads, so the
# two want different values. This matters because the machine is latency-bound,
# not bandwidth-bound: the whole model runs at 183 GB/s against a ~670 GB/s
# scalar ceiling, so the figure of merit is independent loads in flight per
# thread. Measured end to end at context 1 (see the tutorial's
# .local/perf-iteration/cpp-backend-iteration.zh.md):
#
#     depth 2    20.06 ms/token
#     depth 4    20.04            (= the old coupled k_streams value)
#     depth 8    19.89            <- optimum
#     depth 16   20.38
#     depth 32   21.15
#
# The optimum differs from `k_streams`' 4, which is the point of separating
# them: 8 x 3 wide loads = 24 in flight per thread, against 12 before.
#
# `FLAGMEGA_CPP_TILED_DEPTH` overrides it for sweeps without touching the
# scalar path's own tuning.
CPP_TILED_DEPTH = int(os.environ.get("FLAGMEGA_CPP_TILED_DEPTH", "2"))

# Use the SME G2S engine with a batched producer/consumer loop in the GEMV
# kernels. Target selection below additionally requires the flat SME engine.
CPP_USE_SME = os.environ.get("FLAGMEGA_CPP_SME", "1") == "1"

# Two disjoint batches of staging slots. G2S count waits complete the oldest
# batch while retaining the newer one in flight; a full drain after each tile
# loses that issue depth. Four slots hold two groups per batch and cost 96 KB
# at the largest GLU site, within its 112 KB staging budget. Each lane also
# completes its shared reads before the producer may overwrite consumed slots.
CPP_SME_SLOTS = int(os.environ.get("FLAGMEGA_CPP_SME_SLOTS", "4"))

# Padding elements appended to each staged tile, to shift its bank alignment.
# A standalone probe showed +53% on this access pattern from padding, but that
# probe disagreed with the kernel's own achieved bandwidth by 2x, so this is a
# switch to be measured in the real kernel rather than a believed win.
CPP_SME_PAD = int(os.environ.get("FLAGMEGA_CPP_SME_PAD", "0"))

# Chunked payload walk in the fused QKV GEMV. Off because it loses, and the
# reason has now been checked twice. First measured at 20.30 against 20.04
# ms/token: the kernel writes three outputs from one K loop, so a chunk of 8
# triples its live register count. Re-measured after the packed bf16 dot
# halved the inner loop's register needs, in case that was the binding
# constraint -- still slower, 9.391 against 9.245. Register pressure from the
# three fused outputs is the cause, not the arithmetic form.
#
# This leaves QKV the least utilized GEMV site (405 GB/s, 49.5% of peak
# against GLU's 65.4%), so it is where the headroom is -- but it needs fewer
# live outputs per loop, not a wider payload walk.
CPP_QKV_TILED = os.environ.get("FLAGMEGA_CPP_QKV_TILED", "0") == "1"

# Hold the QKV activation element in a register across the payload items one
# thread owns, instead of reloading it per item.
#
# The premise holds: a thread's items are `block_threads` apart and that is a
# whole multiple of `k_lane`, so every item it owns reads a byte-identical
# activation element, and an off-device oracle confirms the hoisted walk
# multiplies the identical (weight, source) multiset for all 128 outputs while
# emitting 25% fewer loads. It is still a measured loss -- 10.31 against 9.56
# ms/token, reproduced in both orders on one card -- so it is off.
#
# The reason is why it matters, because it bounds the whole family: moving the
# activation out of the step loop puts the N items *inside* the unrolled body,
# and the compiler fully unrolls `items * kg` instead of `kg`. That doubled
# body measured +3584 `ml_fma_f32` and +3584 `ml_cvt_f32_bf16`, 27% more
# arithmetic, with spills unchanged at 2386 and address arithmetic unchanged at
# 3 `ml_mad_u32_u16`. The loads it removed were L2 hits on a 4 KB activation,
# while the instructions it added occupy the issue slots this kernel is
# actually limited by -- so it trades cheap loads for expensive issue.
#
# This is the same ordering that makes `CPP_QKV_TILED` lose, by a different
# mechanism: that one widens the weight load and pays in registers, this one
# narrows the load count and pays in issue slots. The site is at 405 GB/s
# (49.5% of peak) because its scalar walk converts each 2-byte weight
# separately -- `ftt::to_float(weight) * ftt::to_float(source)`, no packed
# dot -- and neither knob addresses that.
CPP_QKV_HOIST = os.environ.get("FLAGMEGA_CPP_QKV_HOIST", "0") == "1"

# Reduce an adjacent K pair per thread in the fused QKV GEMV, so the packed
# bf16 dot applies there too.
#
# The scalar walk advances one thread per K element, so a thread's consecutive
# elements are `k_lane` apart and never adjacent -- which is why this is the
# one GEMV family still emitting `to_float(w) * to_float(s)` per element after
# the packed dot landed everywhere else, and why it measures lowest at
# 405 GB/s (49.5% of peak). Pairing halves the work items, and here that is
# exactly `block_threads`, so residency stays at 100% rather than falling off
# the cliff a pair of 4 would reach.
CPP_QKV_PAIR = os.environ.get("FLAGMEGA_CPP_QKV_PAIR", "1") == "1"

# Load the packed weight runs as 4-byte transactions instead of 16-byte ones.
#
# On BI-V150 a 128-bit load is issue-capped near one per cycle per MP (~46% of
# the per-die peak) while 32-bit loads reach ~82%, so narrowing can raise
# throughput even though it issues four times as many instructions. Measured
# neutral on this package (10.380 vs 10.378 ms/token): the advantage shows up
# at high occupancy, and these grid-barrier megakernels are pinned to 16 CTAs,
# one per MP. Off by default; kept because the ordering inverts with occupancy.
CPP_NARROW_LOADS = os.environ.get("FLAGMEGA_CPP_NARROW_LOADS", "0") == "1"


def _target_warp_size(architecture: str) -> int:
    """Warp width for the rendered target, from its registered capability.

    Warp geometry belongs to the target, not to FTT: the reductions fold inside
    a warp before touching shared memory, so the shared slot count follows this
    number. Reading it from the registry means a target with a different warp
    width renders correct buffer sizes instead of silently mis-sizing them.
    """

    from flagmega.targets import get_target, target_names

    for name in target_names():
        target = get_target(name)
        if str(getattr(target, "codegen_architecture", "")) != architecture:
            continue
        width = getattr(getattr(target, "capability", None), "warp_size", None)
        if width:
            return int(width)
    raise CodegenError(
        f"No registered target reports a warp size for architecture "
        f"{architecture!r}; the C++ reductions cannot size their shared buffers."
    )


def _target_capability(architecture: str):
    from flagmega.targets import get_target, target_names
    for name in target_names():
        target = get_target(name)
        if str(getattr(target, "codegen_architecture", "")) == architecture:
            return target.capability
    raise CodegenError(f"No registered C++ capability for {architecture!r}.")


def _cpp_block_threads(descriptor, capability) -> int:
    # Preserve the measured COREX default. NVIDIA follows the saved physical
    # launch plan instead of inheriting a 16-warp, 64-lane Iluvatar setting.
    default = (CPP_BLOCK_THREADS if descriptor["platform"] == "corex"
               else 1 if descriptor["platform"] == "hexagon"
               else int(descriptor["num_warps"]) * int(capability.warp_size))
    try:
        threads = int(os.environ.get("FLAGMEGA_CPP_BLOCK_THREADS", default))
    except ValueError as error:
        raise CodegenError("FLAGMEGA_CPP_BLOCK_THREADS must be an integer.") from error
    if threads <= 0 or threads % capability.warp_size or threads > capability.max_threads_per_block:
        raise CodegenError(
            f"C++ block_threads={threads} must be a positive multiple of the target "
            f"warp size {capability.warp_size}, at most {capability.max_threads_per_block}.")
    return threads


# Kernels of a Hexagon program that keep a prefill call's rows independent of
# each other (padded rows cannot reach a prompt row), and the stateful ones
# whose v73 templates honor valid_rows (state advanced by the prompt rows only,
# padded rows kept finite). A program claims valid-rows/v1 only when every
# kernel is one of these: any other stateful kernel would advance by all rows.
_HEXAGON_ROW_LOCAL_FAMILIES = frozenset({
    "block_fp8", "broadcast_to", "dense_matmul", "elementwise", "embedding", "greedy_sample", "interleaved_projection",
    "matmul_glu", "norm_apply", "norm_stats", "pad", "paged_attention_combine", "paged_attention_partial", "reduce_sum",
    "rotary_embedding", "routed_experts", "slice", "tensor_transform",
})
_HEXAGON_VALID_ROWS_KERNELS = frozenset({
    ("qkv_rope_with_cache", "decode"), ("gdn_convolution", "persistent"), ("gdn_recurrent", "persistent"),
})


def _hexagon_embedding_panels(descriptor) -> bool:
    """A program whose embeddings all read Q8_0 / Q6_K matrices honors embedding-panels/v1 (launch flag bit 2: the
    matrix is another session's LM head in its panel layout, kquant_hvx.h)."""
    embeddings = [call for call in descriptor.get("render_calls", ()) if call["family"] == "embedding"]
    return bool(embeddings) and all(call.get("weight_encoding") in ("Q8_0", "Q6_K") for call in embeddings)


def _hexagon_valid_rows(descriptor) -> bool:
    calls = descriptor.get("render_calls", ())
    return bool(calls) and all(
        call["family"] in _HEXAGON_ROW_LOCAL_FAMILIES
        or (call["family"], call.get("variant")) in _HEXAGON_VALID_ROWS_KERNELS for call in calls)


def describe_cpp_package(module: IRModule) -> dict[str, object]:
    """Extend the shared TIR descriptor with the C++ package's own facts."""

    # The C++ device-function ABI passes one pointer per buffer and types every
    # formal from the ABI of the kernel call that binds it. The pooled calling
    # convention instead folds provable buffer formals into a pool base plus a
    # displacement read from a generated offset table, which leaves those
    # formals with no binding to be typed from and adds a table argument that
    # is not a buffer at all. Ask the shared descriptor for the unpooled
    # convention rather than teaching every template to undo it.
    descriptor = dict(describe_tir_package(module, pool_function_arguments=False))
    if 'counter_epoch_plan' in module.metadata and (
            not descriptor.get('programs') or descriptor.get('platform') != 'nvidia'):
        raise CodegenError('Counter epoch plans require a serial NVIDIA program package.', stage=module.stage)
    if descriptor.get("programs"):
        from .programs import describe_cpp_programs
        return describe_cpp_programs(module, descriptor, _describe_cpp_entry)
    return _describe_cpp_entry(module, descriptor)


def _pair_hexagon_add_row_stats(descriptor) -> None:
    """Hexagon: an FP32 add whose result the next call of the same function
    reduces to per-row square sums (norm_stats/local, RMS) computes those sums
    itself while it writes the rows; the norm_stats call then copies them.

    The pair is recognized from the call list alone: consecutive ordinals of
    one device function, the add's result expression is the statistics'
    source, and the shapes agree (rows x columns, columns a multiple of 32).
    Both kernels still check density at run time; the statistics kernel
    computes its own sums whenever the published ones do not match.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_position = {(owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    for index, add in enumerate(calls):
        if (add.get("family") != "elementwise" or add.get("variant") != "add" or add.get("fusion_lines")
                or owner(add) is None):
            continue
        following = by_position.get((owner(add), int(add["ordinal"]) + 1))
        if following is None:
            continue
        stats = calls[following]
        rows, columns = stats.get("outer_capacity"), stats.get("reduction_capacity")
        if (stats.get("family") != "norm_stats" or stats.get("variant") != "local" or stats.get("use_mean")
                or stats.get("source") != add.get("result") or not isinstance(rows, int)
                or not isinstance(columns, int) or columns % 32 or rows > 4096
                or rows * columns != add.get("local_capacity")):
            continue
        add["row_stats_rows"], add["row_stats_columns"] = rows, columns
        stats["row_stats_from_add"] = True
        calls[index], calls[following] = add, stats
    descriptor["render_calls"] = calls


def _hexagon_call_input_refs(call: dict) -> list[str]:
    """Return exact buffer-expression strings read by a Hexagon kernel call."""
    refs: list[str] = []
    for key in ("source", "lhs", "rhs", "input", "value", "value_row", "stats", "query", "key", "qkv", "qkv_raw",
                "projection_input", "projection_raw", "z", "x", "shared", "hidden", "slots", "weight", "indices", "logits",
                "partial_accumulator", "partial_sum", "partial_max", "gate"):
        val = call.get(key)
        if isinstance(val, str) and val:
            refs.append(val)
    ptrs = call.get("pointers")
    if isinstance(ptrs, dict):
        for val in ptrs.values():
            if isinstance(val, str) and val:
                refs.append(val)
    for sub_key in ("q", "k", "v"):
        sub = call.get(sub_key)
        if isinstance(sub, dict):
            for key in ("input", "stats", "scale", "bias", "cosine", "sine"):
                val = sub.get(key)
                if isinstance(val, str) and val:
                    refs.append(val)
    return refs


def _hexagon_buf_dead_after(fn_list: list[tuple[int, dict]], after_pos: int, buf_expr: object) -> bool:
    """True iff `buf_expr` is a scratch buffer (block_local_data / workspace) never read after `after_pos`."""
    if not isinstance(buf_expr, str) or ("block_local_data" not in buf_expr and "workspace" not in buf_expr):
        return False
    for _, later in fn_list[after_pos + 1:]:
        if buf_expr in _hexagon_call_input_refs(later):
            return False
        if later.get("result") == buf_expr or later.get("output") == buf_expr:
            return True
        if later.get("family") == "paged_attention_partial":
            for out_k in ("partial_max", "partial_sum", "partial_accumulator"):
                v = later.get(out_k)
                if isinstance(v, str) and buf_expr in v:
                    return True
    return True


def _hexagon_w8a8_consumer_fwht(call: dict) -> bool | None:
    """If `call` is guaranteed to take the v81 W8A8 HMX path (with single-group K <= 4096),
    return its `use_fwht` flag (`True` for Q6_K/Q8_0, `False` for Q4_K/Q5_K); else `None`."""
    if call.get("family") not in ("block_fp8", "matmul_glu") or call.get("variant") != "simt":
        return None
    if call.get("activation_quantization") != "fp16_hmx":
        return None
    enc = call.get("weight_encoding")
    if enc not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
        return None
    rows = call.get("local_m", 1)
    k = call.get("k")
    n = call.get("local_n_capacity")
    unit_k = 64 if enc == "Q8_0" else (512 if enc == "Q6_K" else 256)
    if (not isinstance(rows, int) or rows < 128 or rows % 64
            or not isinstance(k, int) or k < 64 or k > 4096 or k % unit_k
            or not isinstance(n, int) or n < 64 or n % 64):
        return None
    return enc in ("Q6_K", "Q8_0")


def _pair_hexagon_qkv_norm_stats(descriptor) -> None:
    """Hexagon: Q/K head-RMS norm_stats immediately preceding qkv_rope_with_cache
    may defer their square-sum computation into qkv_rope_with_cache's UDMA pass
    (eliminating 6-12 MB DDR re-reads per layer). Runtime pointer/shape checks
    keep fallback 100% safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for index, call in enumerate(calls):
        own = owner(call)
        if own is not None and call.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((index, call))
    for own, fn_list in by_owner.items():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
        for pos, (idx_qkv, qkv) in enumerate(fn_list):
            if qkv.get("family") != "qkv_rope_with_cache" or qkv.get("variant") != "decode":
                continue
            qkv_ord = int(qkv["ordinal"])
            heads = [qkv.get("q"), qkv.get("k")]
            for back in (1, 2):
                if pos < back:
                    continue
                idx_st, st = fn_list[pos - back]
                if (int(st["ordinal"]) != qkv_ord - back
                        or st.get("family") != "norm_stats" or st.get("variant") != "local"
                        or st.get("use_mean") or st.get("row_stats_from_add")
                        or st.get("hc_defer_norm_stats")):
                    continue
                st_res = st.get("result")
                if not st_res:
                    continue
                # Verify st_res is never read by any call after qkv in this owner.
                if not _hexagon_buf_dead_after(fn_list, pos, st_res):
                    used_after = False
                    for _, later in fn_list[pos + 1:]:
                        if st_res in _hexagon_call_input_refs(later):
                            used_after = True
                            break
                        if later.get("result") == st_res or later.get("output") == st_res:
                            break
                    if used_after:
                        continue
                for head in heads:
                    if not isinstance(head, dict):
                        continue
                    oc = head.get("outer_capacity")
                    hd = head.get("head_dim")
                    if (not head.get("use_mean") and not head.get("round_before_scale")
                            and isinstance(oc, int) and oc >= 1024
                            and isinstance(hd, int) and hd % 32 == 0 and head.get("apply_capacity") == hd
                            and st.get("source") == head.get("input")
                            and st_res == head.get("stats")
                            and st.get("outer_capacity") == oc
                            and st.get("reduction_capacity") == hd):
                        calls[idx_st]["qkv_defer_norm_stats"] = True
                        break
    descriptor["render_calls"] = calls


def _pair_hexagon_glu_handoff(descriptor) -> None:
    """Hexagon: a matmul_glu call followed (next ordinal, same device function)
    by a block_fp8 projection may hand its output over as packed FP16
    activation tiles in VTCM. Flags only; the kernels check the pointers and
    shapes at run time and otherwise pack as before.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_position = {(owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    for index, glu in enumerate(calls):
        if glu.get("family") != "matmul_glu" or owner(glu) is None:
            continue
        after = by_position.get((owner(glu), int(glu["ordinal"]) + 1))
        if after is None or calls[after].get("family") != "block_fp8":
            continue
        calls[index]["act_handoff_out"] = True
        calls[after]["act_handoff_in"] = True
    descriptor["render_calls"] = calls


def _pair_hexagon_norm_handoff(descriptor) -> None:
    """Hexagon: a norm_apply call may hand its rows to the block_fp8 /
    matmul_glu calls after it in the same device function (until a
    gdn_recurrent, a paged_attention_partial or the next norm_apply) as
    packed FP16 activation tiles in VTCM. Flags only; the kernels check every
    row pointer at run time and otherwise pack as before.
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_position = {(owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    stops = {"gdn_recurrent", "paged_attention_partial", "norm_apply"}
    for index, norm in enumerate(calls):
        if norm.get("family") != "norm_apply" or owner(norm) is None:
            continue
        own = owner(norm)
        norm_ord = int(norm["ordinal"])
        ordinal, takers = norm_ord + 1, []
        while (own, ordinal) in by_position:
            after = calls[by_position[(own, ordinal)]]
            if after.get("family") in stops:
                break
            if after.get("family") in ("block_fp8", "matmul_glu", "interleaved_projection"):
                takers.append(by_position[(own, ordinal)])
            ordinal += 1
        if takers:
            calls[index]["act_handoff_out"] = True
            for taker in takers:
                calls[taker]["act_handoff_in"] = True
            norm_res = norm.get("result")
            fn_list = by_owner[own]
            real_takers = [t for t in takers if isinstance(norm_res, str) and norm_res in _hexagon_call_input_refs(calls[t])]
            contiguous_takers = bool(real_takers) and all(
                int(calls[t]["ordinal"]) == norm_ord + 1 + i for i, t in enumerate(real_takers)
            )
            fwhts = [_hexagon_w8a8_consumer_fwht(calls[t]) for t in real_takers]
            if (contiguous_takers and all(f is not None for f in fwhts) and len(set(fwhts)) == 1
                    and isinstance(norm_res, str) and ("block_local_data" in norm_res or "workspace" in norm_res)):
                last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == real_takers[-1]), None)
                if last_pos is not None and _hexagon_buf_dead_after(fn_list, last_pos, norm_res):
                    calls[index]["w8a8_skip_ddr_write"] = True
                    calls[index]["w8a8_handoff_fwht"] = bool(fwhts[0])
    descriptor["render_calls"] = calls


def _pair_hexagon_gdn_handoff(descriptor) -> None:
    """Hexagon: a gdn_recurrent call followed (next ordinal, same device
    function) by a block_fp8 projection may hand its normalized rows over as
    packed FP16 activation tiles in VTCM. Flags only (checked at run time).
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_position = {(owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    stops = {"gdn_recurrent", "paged_attention_partial", "norm_apply", "routed_experts"}
    for index, rec in enumerate(calls):
        if rec.get("family") != "gdn_recurrent" or owner(rec) is None:
            continue
        own = owner(rec)
        rec_ord = int(rec["ordinal"])
        ordinal, takers = rec_ord + 1, []
        while (own, ordinal) in by_position:
            after_idx = by_position[(own, ordinal)]
            after = calls[after_idx]
            if after.get("family") in stops:
                break
            if after.get("family") == "block_fp8":
                takers.append(after_idx)
            ordinal += 1
        if takers:
            calls[index]["act_handoff_out"] = True
            for taker in takers:
                calls[taker]["act_handoff_in"] = True
            rec_res = rec.get("result")
            if len(takers) == 1 and int(calls[takers[0]]["ordinal"]) == rec_ord + 1:
                fw = _hexagon_w8a8_consumer_fwht(calls[takers[0]])
                if fw is not None and isinstance(rec_res, str) and ("block_local_data" in rec_res or "workspace" in rec_res):
                    fn_list = by_owner[own]
                    last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == takers[0]), None)
                    if last_pos is not None and _hexagon_buf_dead_after(fn_list, last_pos, rec_res):
                        calls[index]["w8a8_skip_ddr_write"] = True
                        calls[index]["w8a8_handoff_fwht"] = bool(fw)
    descriptor["render_calls"] = calls


def _pair_hexagon_gdn_fp16_io(descriptor) -> None:
    """Hexagon v81 W8A8: pair GDN prefill intermediates (in_proj_qkv -> gdn_conv ->
    gdn_recurrent and in_proj_z -> gdn_recurrent, plus gdn_recurrent core -> norm)
    for compact FP16 UDMA handoff, halving ~1.15 GiB/pass of LPDDR5X traffic on 4B.
    Runtime full-chunk (valid_rows == tokens) and pointer/shape checks keep fallback 100% safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    def is_w8a8_mm(call: dict, rows: int, cols: int) -> bool:
        if call.get("family") != "block_fp8" or call.get("variant") != "simt":
            return False
        if call.get("activation_quantization") != "fp16_hmx":
            return False
        enc = call.get("weight_encoding")
        if enc not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
            return False
        unit_k = 64 if enc == "Q8_0" else (512 if enc == "Q6_K" else 256)
        k = call.get("k")
        return (call.get("local_m", 1) == rows and call.get("local_n_capacity") == cols
                and isinstance(k, int) and k >= 64 and k % unit_k == 0
                and rows >= 128 and rows % 64 == 0 and cols >= 64 and cols % 64 == 0)

    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
        n = len(fn_list)
        for pos, (idx_c, c) in enumerate(fn_list):
            fam = c.get("family")
            if fam == "gdn_convolution" and c.get("variant") == "persistent":
                tokens = c.get("tokens", 1)
                ch = c.get("local_capacity", 0)
                if (not isinstance(tokens, int) or tokens < 128 or tokens % 64 != 0
                        or not isinstance(ch, int) or ch < 512 or ch % 512 != 0
                        or ch * 4 > 0xffff or c.get("history", 0) <= 0
                        or tokens * ch * 2 < 2 * 1024 * 1024):
                    continue
                qkv_in = c.get("qkv")
                if isinstance(qkv_in, str) and _hexagon_buf_dead_after(fn_list, pos, qkv_in):
                    for back in range(pos - 1, -1, -1):
                        idx_p, p = fn_list[back]
                        if p.get("result") == qkv_in:
                            if is_w8a8_mm(p, tokens, ch):
                                calls[idx_p]["w8a8_fp16_out"] = True
                            break
                        if qkv_in in _hexagon_call_input_refs(p):
                            break
                conv_res = c.get("result")
                if isinstance(conv_res, str):
                    for fwd in range(pos + 1, n):
                        idx_r, r = fn_list[fwd]
                        if r.get("result") == conv_res or r.get("output") == conv_res:
                            break
                        if conv_res in _hexagon_call_input_refs(r):
                            rec_qkv = r.get("qkv_raw") or r.get("qkv")
                            if (r.get("family") == "gdn_recurrent" and r.get("variant") == "persistent"
                                    and rec_qkv == conv_res and r.get("tokens") == tokens
                                    and r.get("key_dim") == 128 and r.get("value_dim") == 128
                                    and isinstance(r.get("value_heads"), int) and 0 < r["value_heads"] <= 32
                                    and _hexagon_buf_dead_after(fn_list, fwd, conv_res)):
                                calls[idx_c]["w8a8_fp16_out"] = True
                            break
            elif fam == "gdn_recurrent" and c.get("variant") == "persistent":
                tokens = c.get("tokens", 1)
                vd = c.get("value_dim", 0)
                vh = c.get("value_heads", 0)
                if (not isinstance(tokens, int) or tokens < 128 or tokens % 64 != 0
                        or not isinstance(vd, int) or vd <= 0 or vd % 64 != 0
                        or not isinstance(vh, int) or vh <= 0 or vh > 32):
                    continue
                nv = vh * vd
                if nv % 64 != 0 or nv > 4096 or tokens * nv * 2 < 2 * 1024 * 1024:
                    continue
                if not calls[idx_c].get("act_handoff_out"):
                    continue
                if c.get("key_dim") == 128 and vd == 128 and nv * 4 <= 0xffff:
                    calls[idx_c]["w8a8_core_fp16_out"] = True
                z_in = c.get("z")
                if isinstance(z_in, str) and _hexagon_buf_dead_after(fn_list, pos, z_in):
                    for back in range(pos - 1, -1, -1):
                        idx_p, p = fn_list[back]
                        if p.get("result") == z_in:
                            if is_w8a8_mm(p, tokens, nv):
                                calls[idx_p]["w8a8_fp16_out"] = True
                            break
                        if z_in in _hexagon_call_input_refs(p):
                            break
    descriptor["render_calls"] = calls


def _pair_hexagon_gate_handoff(descriptor) -> None:
    """Hexagon: an elementwise mul call (the attention output gate) followed
    (next ordinal, same device function) by a block_fp8 projection may hand
    its rows over as packed FP16 activation tiles in VTCM; it gets the
    projection's K as its row width. Flags only (checked at run time).
    """
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_position = {(owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    for index, gate in enumerate(calls):
        if gate.get("family") != "elementwise" or gate.get("variant") != "mul" or owner(gate) is None:
            continue
        own = owner(gate)
        after = by_position.get((own, int(gate["ordinal"]) + 1))
        if after is None or calls[after].get("family") != "block_fp8" or not isinstance(calls[after].get("k"), int):
            continue
        calls[index]["handoff_width"] = calls[after]["k"]
        calls[after]["act_handoff_in"] = True
        fw = _hexagon_w8a8_consumer_fwht(calls[after])
        gate_res = gate.get("result")
        if fw is not None and isinstance(gate_res, str) and "block_local_data" in gate_res:
            fn_list = by_owner[own]
            last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == after), None)
            if last_pos is not None and _hexagon_buf_dead_after(fn_list, last_pos, gate_res):
                calls[index]["w8a8_skip_ddr_write"] = True
                calls[index]["w8a8_handoff_fwht"] = bool(fw)
    descriptor["render_calls"] = calls


def _pair_hexagon_combine_handoff(descriptor) -> None:
    """Hexagon: a single-shard paged_attention_combine followed (next ordinal,
    same device function) by a block_fp8 projection (o_proj) may hand its
    rows over as packed FP16 activation tiles in VTCM."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_position = {(owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
    for index, comb in enumerate(calls):
        if (comb.get("family") != "paged_attention_combine" or comb.get("context_shards") != 1
                or not isinstance(comb.get("head_dim"), int) or comb["head_dim"] % 32
                or owner(comb) is None):
            continue
        own = owner(comb)
        after = by_position.get((own, int(comb["ordinal"]) + 1))
        if after is None:
            continue
        mm = calls[after]
        if mm.get("family") == "elementwise" and mm.get("variant") == "mul" and mm.get("w8a8_skip_ddr_write"):
            k = mm.get("handoff_width")
            cap = comb.get("local_capacity")
            if (isinstance(k, int) and k >= 64 and k % 64 == 0 and k % comb["head_dim"] == 0
                    and comb["head_dim"] % 64 == 0 and isinstance(cap, int) and cap % k == 0):
                rows = cap // k
                comb_res = comb.get("result")
                fn_list = by_owner[own]
                last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == after), None)
                before = by_position.get((own, int(comb["ordinal"]) - 1))
                if (rows >= 128 and rows % 64 == 0 and isinstance(comb_res, str)
                        and mm.get("lhs") == comb_res and mm.get("rhs") != comb_res
                        and last_pos is not None and _hexagon_buf_dead_after(fn_list, last_pos, comb_res)
                        and before is not None and calls[before].get("family") == "paged_attention_partial"
                        and calls[before].get("context_shards") == 1):
                    calls[index]["handoff_rows"] = rows
                    calls[index]["handoff_width"] = k
                    calls[index]["fuse_into_partial_fp16_ddr"] = True
            continue
        rows, k = mm.get("local_m", 1), mm.get("k")
        if (mm.get("family") != "block_fp8" or not isinstance(rows, int) or rows <= 64 or rows % 32
                or not isinstance(k, int) or k % comb["head_dim"] or rows * k != comb.get("local_capacity")):
            continue
        calls[index]["act_handoff_out"] = True
        calls[index]["handoff_rows"] = rows
        calls[index]["handoff_width"] = k
        calls[after]["act_handoff_in"] = True
        fw = _hexagon_w8a8_consumer_fwht(mm)
        comb_res = comb.get("result")
        if fw is not None and isinstance(comb_res, str) and "block_local_data" in comb_res:
            fn_list = by_owner[own]
            last_pos = next((p for p, (idx_c, _) in enumerate(fn_list) if idx_c == after), None)
            if last_pos is not None and _hexagon_buf_dead_after(fn_list, last_pos, comb_res):
                calls[index]["w8a8_skip_ddr_write"] = True
                calls[index]["w8a8_handoff_fwht"] = bool(fw)
                if (not fw and rows >= 128 and rows % 64 == 0 and k >= 64 and k % 64 == 0
                        and k <= 4096 and comb["head_dim"] % 64 == 0):
                    before = by_position.get((own, int(comb["ordinal"]) - 1))
                    if (before is not None and calls[before].get("family") == "paged_attention_partial"
                            and calls[before].get("context_shards") == 1):
                        calls[index]["fuse_into_partial"] = True
    descriptor["render_calls"] = calls

    paired_combine = {}
    for comb in calls:
        if not (comb.get("fuse_into_partial") or comb.get("fuse_into_partial_fp16_ddr")):
            continue
        own = owner(comb)
        before = by_position.get((own, int(comb["ordinal"]) - 1))
        if before is not None:
            paired_combine[str(calls[before]["symbol"])] = (str(comb["symbol"]), f"{comb['symbol']}__arm_combine")
    if not paired_combine:
        return

    def wire_combine_events(events):
        events = [dict(ev) for ev in events]
        for i, ev in enumerate(events):
            sym = str(ev.get("symbol", ""))
            if sym not in paired_combine:
                continue
            comb_sym, arm_sym = paired_combine[sym]
            for j in range(i + 1, len(events)):
                if events[j].get("kind") == "barrier":
                    continue
                if str(events[j].get("symbol", "")) == comb_sym:
                    ev["arm_epilogue_symbol"] = arm_sym
                    ev["arm_epilogue_arguments"] = events[j].get("arguments", "")
                    events[i] = ev
                break
        return events

    if "entry_events" in descriptor:
        descriptor["entry_events"] = wire_combine_events(descriptor["entry_events"])
    if "device_functions" in descriptor:
        dev_fns = []
        for fn in descriptor["device_functions"]:
            fn = dict(fn)
            sched = dict(fn.get("schedule", {}))
            if "consumer_events" in sched:
                sched["consumer_events"] = wire_combine_events(sched["consumer_events"])
            fn["schedule"] = sched
            dev_fns.append(fn)
        descriptor["device_functions"] = dev_fns


def _pair_hexagon_attn_fp16_io(descriptor) -> None:
    """Hexagon v81 W8A8: pair attention prefill intermediates (q/k/v_proj ->
    qkv_rope_with_cache -> paged_attention_partial) for compact FP16 UDMA handoff,
    halving up to 336 MB/pass of Q/K/V/Q_rot LPDDR5X traffic on 1.7B and 144 MB on 4B.
    Runtime full-chunk (valid_rows == tokens) and pointer/shape checks keep fallback 100% safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    def is_w8a8_mm(call: dict, rows: int, cols: int) -> bool:
        if call.get("family") != "block_fp8" or call.get("variant") != "simt":
            return False
        if call.get("activation_quantization") != "fp16_hmx":
            return False
        enc = call.get("weight_encoding")
        if enc not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
            return False
        unit_k = 64 if enc == "Q8_0" else (512 if enc == "Q6_K" else 256)
        k = call.get("k")
        return (call.get("local_m", 1) == rows and call.get("local_n_capacity") == cols
                and isinstance(k, int) and k >= 64 and k % unit_k == 0
                and rows >= 128 and rows % 64 == 0 and cols >= 64 and cols % 64 == 0
                and rows * cols * 2 >= 1024 * 1024)

    by_owner: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        own = owner(c)
        if own is not None and c.get("ordinal") is not None:
            by_owner.setdefault(own, []).append((idx, c))
    for fn_list in by_owner.values():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
        n = len(fn_list)
        for pos, (idx_c, c) in enumerate(fn_list):
            if c.get("family") == "rope" and c.get("variant") == "decode":
                # Standalone RoPE (no-QK-Norm models such as MiniCPM5-15B): pair Q_proj -> rope -> paged_attention_partial
                # for compact FP16 UDMA IO + g_q_max_board (eliminating L2 flushes, scan_q, and half of Q DDR traffic).
                hd = c.get("head_dim", 0)
                rot = c.get("rotary_dim", hd)
                cap = c.get("local_capacity", 0)
                q_out = c.get("result")
                if (not isinstance(hd, int) or hd <= 0 or hd % 64 != 0
                        or not isinstance(rot, int) or rot <= 0 or rot % 64 != 0 or rot > hd
                        or not isinstance(cap, int) or cap * 4 < 2 * 1024 * 1024
                        or not isinstance(q_out, str) or ("block_local_data" not in q_out and "workspace" not in q_out)
                        or pos + 1 >= n):
                    continue
                idx_r, r = fn_list[pos + 1]
                if (int(r["ordinal"]) != int(c["ordinal"]) + 1
                        or r.get("family") != "paged_attention_partial"
                        or r.get("context_shards") != 1
                        or r.get("head_dim") != hd
                        or q_out not in str(r.get("query", ""))):
                    continue
                qh = r.get("num_query_heads", 0)
                if not isinstance(qh, int) or qh <= 0 or cap % (qh * hd) != 0:
                    continue
                tokens = cap // (qh * hd)
                if tokens < 128 or tokens % 64 != 0 or r.get("local_capacity") != tokens * qh:
                    continue
                dead_out = True
                for _, later in fn_list[pos + 2:]:
                    if any(q_out in ref for ref in _hexagon_call_input_refs(later)):
                        dead_out = False
                        break
                    if later.get("result") == q_out or later.get("output") == q_out:
                        break
                if dead_out:
                    calls[idx_c]["w8a8_q_fp16_out"] = True
                q_in = c.get("source")
                if isinstance(q_in, str) and _hexagon_buf_dead_after(fn_list, pos, q_in):
                    for back in range(pos - 1, -1, -1):
                        idx_p, p = fn_list[back]
                        if p.get("result") == q_in:
                            if is_w8a8_mm(p, tokens, qh * hd):
                                calls[idx_p]["w8a8_fp16_out"] = True
                            break
                        if q_in in _hexagon_call_input_refs(p):
                            break
                continue
            if c.get("family") != "qkv_rope_with_cache" or c.get("variant") != "decode":
                continue
            q = c.get("q")
            k = c.get("k")
            v = c.get("v")
            if not (isinstance(q, dict) and isinstance(k, dict) and isinstance(v, dict)):
                continue
            tokens = c.get("num_tokens", 1)
            hd = q.get("head_dim", 0)
            kvh = c.get("num_kv_heads", 0)
            q_rot = q.get("rotary_dim", hd)
            k_rot = k.get("rotary_dim", k.get("head_dim", 0))
            if (q.get("use_mean") or k.get("use_mean") or q.get("round_before_scale") or k.get("round_before_scale")
                    or not isinstance(tokens, int) or tokens < 128 or tokens % 64 != 0
                    or not isinstance(hd, int) or hd <= 0 or hd % 64 != 0
                    or k.get("head_dim") != hd or c.get("v_head_dim") != hd
                    or q.get("apply_capacity") != hd or k.get("apply_capacity") != hd
                    or q_rot != k_rot or not isinstance(q_rot, int) or q_rot % 64 != 0 or q_rot > hd
                    or not isinstance(kvh, int) or kvh <= 0
                    or not isinstance(q.get("outer_capacity"), int) or q["outer_capacity"] % tokens != 0
                    or k.get("outer_capacity") != tokens * kvh
                    or v.get("capacity") != tokens * kvh * hd):
                continue
            qh = q["outer_capacity"] // tokens
            if qh <= 0 or qh > 256 or tokens * qh * hd * 4 < 1024 * 1024:
                continue
            # 1. Pair Q/K/V producer block_fp8 projections -> compact FP16 UDMA output
            for buf, cols in ((q.get("input"), qh * hd), (k.get("input"), kvh * hd), (v.get("input"), kvh * hd)):
                if not isinstance(buf, str) or not _hexagon_buf_dead_after(fn_list, pos, buf):
                    continue
                for back in range(pos - 1, -1, -1):
                    idx_p, p = fn_list[back]
                    if p.get("result") == buf:
                        if is_w8a8_mm(p, tokens, cols):
                            calls[idx_p]["w8a8_fp16_out"] = True
                        break
                    # Skip deferred Q/K head-RMS norm_stats (they never read the buffer).
                    if (p.get("family") == "norm_stats" and p.get("source") == buf
                            and p.get("qkv_defer_norm_stats")
                            and isinstance(p.get("outer_capacity"), int) and p["outer_capacity"] >= 1024):
                        continue
                    if buf in _hexagon_call_input_refs(p):
                        break
            # 2. Pair Q_rot output -> paged_attention_partial compact FP16 UDMA handoff
            q_out = q.get("output")
            if isinstance(q_out, str) and ("block_local_data" in q_out or "workspace" in q_out) and pos + 1 < n:
                idx_r, r = fn_list[pos + 1]
                if (int(r["ordinal"]) == int(c["ordinal"]) + 1
                        and r.get("family") == "paged_attention_partial"
                        and r.get("context_shards") == 1
                        and r.get("head_dim") == hd
                        and r.get("num_query_heads") == qh
                        and r.get("local_capacity") == tokens * qh
                        and q_out in str(r.get("query", ""))):
                    dead = True
                    for _, later in fn_list[pos + 2:]:
                        if any(q_out in ref for ref in _hexagon_call_input_refs(later)):
                            dead = False
                            break
                        if later.get("result") == q_out or later.get("output") == q_out:
                            break
                    if dead:
                        calls[idx_c]["w8a8_q_fp16_out"] = True
    descriptor["render_calls"] = calls


def _pair_hexagon_hc_fusions(descriptor) -> None:
    """Hexagon: pair Hyper-Connections (HC=4) broadcast/sigmoid/mul/reduce/add chains
    into single-pass HVX kernels via runtime pointer boards (hc_fusion.h):
      1. broadcast_to(tile) + elementwise/mul
      2. sigmoid(up) + mul(norm, gate) + reduce_sum + scale
      3. broadcast_to(inj) + broadcast_to(blk) + mul + add (+ optional RMS row_stats)
    Only defers dead block_local_data intermediates; kernels verify pointers at runtime."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    def expr_refs(call):
        refs = []
        for k in ("source", "lhs", "rhs", "input", "query", "key", "value", "x", "shared", "hidden"):
            v = call.get(k)
            if isinstance(v, str) and v:
                refs.append(v)
        return refs

    def is_dead_after(fn_list, after_pos, buf_expr):
        if not isinstance(buf_expr, str) or "block_local_data" not in buf_expr:
            return False
        for _, c in fn_list[after_pos + 1:]:
            if buf_expr in expr_refs(c):
                return False
            if c.get("result") == buf_expr or c.get("output") == buf_expr:
                return True
        return True

    by_fn: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(calls):
        fn = owner(c)
        if fn is not None and c.get("ordinal") is not None:
            by_fn.setdefault(fn, []).append((idx, c))

    claimed: set[int] = set()
    for fn, fn_list in by_fn.items():
        fn_list.sort(key=lambda item: int(item[1]["ordinal"]))
        n = len(fn_list)

        # Pattern 3: pack0(broadcast) ... pack1(broadcast) -> mul -> add
        for pos in range(n - 2):
            i1, c1 = fn_list[pos]
            i2, c2 = fn_list[pos + 1]
            i3, c3 = fn_list[pos + 2]
            if i1 in claimed or i2 in claimed or i3 in claimed:
                continue
            if (int(c2["ordinal"]) != int(c1["ordinal"]) + 1 or int(c3["ordinal"]) != int(c2["ordinal"]) + 1):
                continue
            if (c1.get("family") != "broadcast_to" or c1.get("variant") != "local" or c1.get("source") is None):
                continue
            cap = c1.get("capacity")
            if not isinstance(cap, int) or cap < 4096 or cap % 32 != 0:
                continue
            if (c2.get("family") != "elementwise" or c2.get("variant") != "mul" or c2.get("fusion_lines")
                    or c2.get("local_capacity") != cap):
                continue
            if (c3.get("family") != "elementwise" or c3.get("variant") != "add" or c3.get("fusion_lines")
                    or c3.get("local_capacity") != cap or c3.get("epilogue_mm_side") is not None):
                continue
            b1_res = c1.get("result")
            if c2.get("lhs") == b1_res:
                other_op = c2.get("rhs")
            elif c2.get("rhs") == b1_res:
                other_op = c2.get("lhs")
            else:
                continue
            c2_res = c2.get("result")
            if c2_res not in (c3.get("lhs"), c3.get("rhs")) or c3.get("result") == c2_res:
                continue
            if c3.get("result") == c1.get("source"):
                # Allow res == blk only when delta (c2_res) is a disjoint block_local_data scratch buffer.
                streams_op = c3.get("lhs") if c3.get("rhs") == c2_res else c3.get("rhs")
                if streams_op == c2_res or (isinstance(streams_op, str) and "block_local_data" in streams_op):
                    continue
                def _bld_off(expr: object) -> int | None:
                    if not isinstance(expr, str) or "block_local_data" not in expr:
                        return None
                    m_off = re.search(r"\+\s*(\d+)", expr)
                    return int(m_off.group(1)) if m_off else 0
                o2, o3 = _bld_off(c2_res), _bld_off(c3.get("result"))
                if o2 is None or o3 is None or abs(o2 - o3) < cap:
                    continue
            if not is_dead_after(fn_list, pos + 1, b1_res) or not is_dead_after(fn_list, pos + 2, c2_res):
                continue
            # Find matching pack0 earlier in the same function
            p0_pos = None
            for back in range(pos - 1, -1, -1):
                ib, cb = fn_list[back]
                if cb.get("result") == other_op:
                    if (ib not in claimed and cb.get("family") == "broadcast_to" and cb.get("variant") == "local"
                            and cb.get("source") is not None and cb.get("capacity") == cap):
                        p0_pos = back
                    break
                if other_op in expr_refs(cb):
                    break
            if p0_pos is None or not is_dead_after(fn_list, pos + 1, other_op):
                continue
            i0, c0 = fn_list[p0_pos]
            c0["hc_defer_inj_m1"] = True
            c1["hc_defer_inj_m2"] = True
            c2["hc_defer_inj_mul"] = True
            c3["hc_consume_inj_add"] = True
            claimed.update((i0, i1, i2, i3))

        # Pattern 2: sigmoid(up) -> mul(norm, gate) -> reduce_sum -> scale
        for pos in range(n - 3):
            i0, c0 = fn_list[pos]
            i1, c1 = fn_list[pos + 1]
            i2, c2 = fn_list[pos + 2]
            i3, c3 = fn_list[pos + 3]
            if i0 in claimed or i1 in claimed or i2 in claimed or i3 in claimed:
                continue
            if (int(c1["ordinal"]) != int(c0["ordinal"]) + 1
                    or int(c2["ordinal"]) != int(c1["ordinal"]) + 1
                    or int(c3["ordinal"]) != int(c2["ordinal"]) + 1):
                continue
            cap = c0.get("local_capacity")
            if (c0.get("family") != "elementwise" or c0.get("variant") != "sigmoid" or c0.get("fusion_lines")
                    or not isinstance(cap, int) or cap < 4096 or cap % 32 != 0):
                continue
            if (c1.get("family") != "elementwise" or c1.get("variant") != "mul" or c1.get("fusion_lines")
                    or c1.get("local_capacity") != cap):
                continue
            if (c2.get("family") != "reduce_sum" or c2.get("variant") != "local" or c2.get("identity")
                    or not isinstance(c2.get("rows"), int) or not isinstance(c2.get("capacity"), int)
                    or c2["capacity"] < 2 or c2["rows"] * c2["capacity"] != cap):
                continue
            if (c3.get("family") != "elementwise" or c3.get("variant") != "scale" or c3.get("fusion_lines")
                    or c3.get("local_capacity") != c2["rows"]):
                continue
            if (c0.get("result") not in (c1.get("lhs"), c1.get("rhs"))
                    or c1.get("result") != c2.get("source")
                    or c2.get("result") != c3.get("lhs")):
                continue
            if (not is_dead_after(fn_list, pos + 1, c0.get("result"))
                    or not is_dead_after(fn_list, pos + 2, c1.get("result"))
                    or not is_dead_after(fn_list, pos + 3, c2.get("result"))):
                continue
            c0["hc_defer_mix_sig"] = True
            c1["hc_defer_mix_mul"] = True
            c2["hc_defer_mix_red"] = True
            c3["hc_consume_mix_scale"] = True
            claimed.update((i0, i1, i2, i3))
            # Compact FP16 UDMA output for hc_up -> hc_try_mix_scale (halves 32 MB/layer -> 16 MB/layer
            # and unlocks 256 KB VTCM vgather exact FP32 sigmoid(fp16) LUT in hc_try_mix_scale!).
            if pos >= 1:
                i_up, c_up = fn_list[pos - 1]
                up_buf = c0.get("lhs")
                up_rows = c_up.get("local_m", 1)
                up_cols = c_up.get("local_n_capacity")
                up_k = c_up.get("k")
                up_quant = c_up.get("weight_encoding")
                unit_k = 64 if up_quant == "Q8_0" else (512 if up_quant == "Q6_K" else 256)
                if (int(c0["ordinal"]) == int(c_up["ordinal"]) + 1
                        and c_up.get("family") == "block_fp8" and c_up.get("variant") == "simt"
                        and c_up.get("activation_quantization") == "fp16_hmx"
                        and c_up.get("result") == up_buf
                        and is_dead_after(fn_list, pos + 3, up_buf)
                        and up_quant in ("Q8_0", "Q4_K", "Q5_K", "Q6_K")
                        and isinstance(up_rows, int) and up_rows >= 128 and up_rows % 64 == 0
                        and isinstance(up_cols, int) and up_cols >= 64 and up_cols % 64 == 0
                        and isinstance(up_k, int) and up_k >= 64 and up_k % unit_k == 0
                        and up_rows * up_cols == cap
                        and up_rows * up_cols * 2 >= 1024 * 1024):
                    calls[i_up]["w8a8_fp16_out"] = True

        # Pattern 1: broadcast_to(tile) -> elementwise/mul
        for pos in range(n - 1):
            i0, c0 = fn_list[pos]
            i1, c1 = fn_list[pos + 1]
            if i0 in claimed or i1 in claimed:
                continue
            if int(c1["ordinal"]) != int(c0["ordinal"]) + 1:
                continue
            cap = c0.get("capacity")
            if (c0.get("family") != "broadcast_to" or c0.get("variant") != "local" or c0.get("source") is None
                    or not isinstance(cap, int) or cap < 4096 or cap % 32 != 0):
                continue
            if (c1.get("family") != "elementwise" or c1.get("variant") != "mul" or c1.get("fusion_lines")
                    or c1.get("local_capacity") != cap):
                continue
            b_res = c0.get("result")
            if b_res not in (c1.get("lhs"), c1.get("rhs")) or not is_dead_after(fn_list, pos + 1, b_res):
                continue
            c0["hc_defer_to_mul"] = True
            c1["hc_consume_tile_mul"] = True
            claimed.update((i0, i1))
            # Pattern 4: (optional norm_stats) -> norm_apply -> broadcast_to(tile) -> mul
            if pos >= 1:
                inorm, c_norm = fn_list[pos - 1]
                other_op = c1.get("lhs") if c1.get("rhs") == b_res else c1.get("rhs")
                if (inorm not in claimed
                        and int(c0["ordinal"]) == int(c_norm["ordinal"]) + 1
                        and c_norm.get("family") == "norm_apply" and c_norm.get("variant") == "local"
                        and not c_norm.get("use_mean") and not c_norm.get("round_before_scale")
                        and c_norm.get("local_capacity") == cap
                        and isinstance(c_norm.get("normalization_size"), int)
                        and c_norm["normalization_size"] >= 32
                        and c_norm["normalization_size"] % 32 == 0
                        and cap % c_norm["normalization_size"] == 0
                        and c_norm.get("result") == other_op
                        and is_dead_after(fn_list, pos + 1, other_op)):
                    # Verify c1.result does not overlap c_norm.source (same exact pointer is safe per-row, partial overlap is not).
                    def _bld_off4(expr: object) -> int | None:
                        if not isinstance(expr, str) or "block_local_data" not in expr:
                            return None
                        m_off = re.search(r"\+\s*(\d+)", expr)
                        return int(m_off.group(1)) if m_off else 0
                    o_src, o_res = _bld_off4(c_norm.get("source")), _bld_off4(c1.get("result"))
                    safe_out = (c1.get("result") == c_norm.get("source")
                                or o_src is None or o_res is None or abs(o_res - o_src) >= cap)
                    if safe_out:
                        c_norm["act_handoff_out"] = False
                        c_norm["hc_defer_norm_to_tile_mul"] = True
                        claimed.add(inorm)
                        if pos >= 2:
                            istats, c_st = fn_list[pos - 2]
                            norm_cols = c_norm["normalization_size"]
                            norm_rows = cap // norm_cols
                            if (istats not in claimed
                                    and int(c_norm["ordinal"]) == int(c_st["ordinal"]) + 1
                                    and c_st.get("family") == "norm_stats" and c_st.get("variant") == "local"
                                    and not c_st.get("use_mean")
                                    and not c_st.get("row_stats_from_add")
                                    and c_st.get("outer_capacity") == norm_rows
                                    and c_st.get("reduction_capacity") == norm_cols
                                    and c_st.get("source") == c_norm.get("source")
                                    and c_st.get("result") == c_norm.get("stats")
                                    and is_dead_after(fn_list, pos - 1, c_st.get("result"))):
                                c_st["hc_defer_norm_stats"] = True
                                claimed.add(istats)

    descriptor["render_calls"] = calls


def _pair_hexagon_matmul_residual(descriptor) -> None:
    """Hexagon: a multi-row HMX block_fp8/simt projection (o_proj, mlp_down,
    gdn_out_proj) immediately followed by an FP32 elementwise/add (residual)
    may fuse the residual add (and optional RMS row square sums) directly into
    hmx2_store's epilogue, eliminating intermediate DDR/L2 write+read and the
    entire add kernel launch. Exact IEEE FP32 addition, 100% fallback-safe."""
    calls = [dict(call) for call in descriptor.get("render_calls", ())]

    def owner(call):
        ordinal = call.get("ordinal")
        symbol = str(call.get("symbol", ""))
        marker = f"_call_{ordinal}_"
        return symbol.split(marker)[0] if ordinal is not None and marker in symbol else None

    by_position = {(owner(call), call.get("ordinal")): index for index, call in enumerate(calls)}
    paired_symbols = {}  # mm_symbol -> (add_symbol, arm_symbol)
    for index, mm in enumerate(calls):
        if (mm.get("family") != "block_fp8" or mm.get("variant") != "simt"
                or mm.get("activation_quantization") != "fp16_hmx"
                or mm.get("weight_encoding") not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0")
                or owner(mm) is None):
            continue
        rows, cols = mm.get("local_m", 1), mm.get("local_n_capacity")
        if not isinstance(rows, int) or rows <= 1 or not isinstance(cols, int) or cols % 32:
            continue
        after = by_position.get((owner(mm), int(mm["ordinal"]) + 1))
        if after is None:
            continue
        add = calls[after]
        if (add.get("family") != "elementwise" or add.get("variant") != "add" or add.get("fusion_lines")
                or add.get("local_capacity") != rows * cols):
            continue
        mm_res = mm.get("result")
        if not mm_res or mm_res == add.get("result"):
            continue
        if add.get("lhs") == mm_res and add.get("rhs") != mm_res:
            mm_side = "lhs"
        elif add.get("rhs") == mm_res and add.get("lhs") != mm_res:
            mm_side = "rhs"
        else:
            continue
        add["epilogue_mm_side"] = mm_side
        add["epilogue_rows"] = rows
        add["epilogue_cols"] = cols
        calls[after] = add
        paired_symbols[str(mm["symbol"])] = (str(add["symbol"]), f"{add['symbol']}__arm_epilogue")
    descriptor["render_calls"] = calls
    if not paired_symbols:
        return

    def wire_events(events):
        events = [dict(ev) for ev in events]
        for i, ev in enumerate(events):
            sym = str(ev.get("symbol", ""))
            if sym not in paired_symbols:
                continue
            add_sym, arm_sym = paired_symbols[sym]
            for j in range(i + 1, len(events)):
                if events[j].get("kind") == "barrier":
                    continue
                if str(events[j].get("symbol", "")) == add_sym:
                    ev["arm_epilogue_symbol"] = arm_sym
                    ev["arm_epilogue_arguments"] = events[j].get("arguments", "")
                    events[i] = ev
                break
        return events

    if "entry_events" in descriptor:
        descriptor["entry_events"] = wire_events(descriptor["entry_events"])
    if "device_functions" in descriptor:
        dev_fns = []
        for fn in descriptor["device_functions"]:
            fn = dict(fn)
            sched = dict(fn.get("schedule", {}))
            if "consumer_events" in sched:
                sched["consumer_events"] = wire_events(sched["consumer_events"])
            fn["schedule"] = sched
            dev_fns.append(fn)
        descriptor["device_functions"] = dev_fns


def _describe_cpp_entry(module, descriptor):
    descriptor = dict(descriptor)
    platform = str(descriptor.get("platform", ""))
    architecture = str(descriptor.get("target_architecture", ""))
    registry = CppTemplateRegistry()
    specs = tuple(
        CppKernelTemplateSpec(
            str(value["kernel"]),
            str(value["variant"]),
            platform or None,
            architecture or None,
        )
        for value in descriptor.get("kernel_template_specs", ())
    )
    missing = tuple(
        f"{spec.kernel}/{spec.variant}"
        for spec in specs
        if not registry.available(spec)
    )
    if missing:
        raise CodegenError(
            "The C++ backend has no template for kernel(s) "
            f"{list(missing)}. Add them under {registry.root}, or compile this "
            "model with the Triton backend.",
            stage=module.stage,
        )
    _reject_unsupported_constructs(descriptor, module)
    if descriptor.get("distributed_entry") and tuple(descriptor["grid"][1:]) != (1, 1):
        raise CodegenError("C++ distributed mesh addressing requires a one-dimensional physical launch grid.")
    if platform == "hexagon":
        _pair_hexagon_add_row_stats(descriptor)
        _pair_hexagon_qkv_norm_stats(descriptor)
        _pair_hexagon_glu_handoff(descriptor)
        _pair_hexagon_norm_handoff(descriptor)
        _pair_hexagon_gdn_handoff(descriptor)
        _pair_hexagon_gdn_fp16_io(descriptor)
        _pair_hexagon_attn_fp16_io(descriptor)
        _pair_hexagon_gate_handoff(descriptor)
        _pair_hexagon_combine_handoff(descriptor)
        _pair_hexagon_matmul_residual(descriptor)
        _pair_hexagon_hc_fusions(descriptor)
    # Derive the per-call GEMV knobs first: the arena size below reads the
    # weight group stride this fills in.
    _gemv_k_streams(descriptor)
    from flagmega.codegen.cpp.readonly_layout import select_readonly_layouts
    # The flat SME ISA and FIFO count waits are an ivcore11 capability.
    capability = _target_capability(architecture)
    # Lowering freezes the actual target capability, including injected
    # machine overrides. The registry is only a fallback for legacy IR.
    snapshot = module.metadata.get("target_capability")
    if isinstance(snapshot, Mapping):
        from types import SimpleNamespace
        capability = SimpleNamespace(**snapshot)
    block_threads = _cpp_block_threads(descriptor, capability)
    warp_size = int(capability.warp_size)
    if platform == "nvidia" and warp_size != 32:
        raise CodegenError("NVIDIA FTT requires the target's physical 32-lane warp contract.")
    use_sme = CPP_USE_SME and getattr(capability, "supports_flat_sme_count_wait", False)
    if use_sme:
        descriptor.update(block_threads=block_threads, warp_size=warp_size,
                          sme_slots=CPP_SME_SLOTS, sme_pad=CPP_SME_PAD)
        descriptor["readonly_device_layout"] = select_readonly_layouts(module, descriptor)
        for call in descriptor.get("render_calls", ()):
            if call.get("cpp_shard_major_weight") and call.get("variant") == "packed_k_major_gemv_norm_stats":
                groups = call["local_k_capacity"] // call["weight_k_lane"]
                tiles = call["local_n_capacity"] * call["weight_k_lane"] // 512
                concurrency = block_threads // warp_size // tiles
                if groups % (6 * concurrency) == 0:
                    call["sme_slots"] = 6
            if call.get("family") == "qkv_parallel_linear":
                outputs = call.get("outputs", ())
                source_walk = _affine_source_walk(call.get("source_offset", ""), "qkv_local_k_offsets")
                if source_walk is not None:
                    call["cpp_sme_source_base"], call["cpp_sme_source_stride"] = source_walk
                call["cpp_fused_sme"] = (
                    block_threads == 1024 and CPP_SME_PAD == 0
                    and call.get("k_lane") == 16
                    and call.get("n_lane") == 4
                    and [o["local_n_capacity"] for o in outputs] == [128, 64, 64]
                    and [o["weight_group_start"] for o in outputs] == [0, 32, 48]
                    and call.get("k_predicate_redundant")
                    and call.get("local_k_capacity", 0) % 256 == 0
                    and call.get("weight_n_group_stride") == 64
                    and call.get("weight_k_group_stride") == 4096
                    and source_walk is not None and source_walk[1] == 1
                    and call.get("weight_owner_stride") == (call.get("local_k_capacity", 0) // 16) * 4096)
        # A schedule barrier immediately after the call drains every CTA's
        # partial readers before any following call can reuse shared storage.
        # Standalone calls and schedules without that proof retain the exit
        # rendezvous in the fused template.
        _mark_shared_exit_barriers(descriptor)
    descriptor.update({
        "schema": CPP_PACKAGE_DESCRIPTOR_SCHEMA,
        "kernel_templates": tuple(registry.resolve(spec) for spec in specs),
        "entry_template": "entrypoints/call_graph.cpp.jinja",
        "block_threads": block_threads,
        "tiled_depth": CPP_TILED_DEPTH,
        # Warp geometry is a target property, not an FTT constant: the
        # reductions fold inside a warp before touching shared memory, so the
        # slot count follows the target's warp size. Taken from the registered
        # target's capability rather than hardcoded, so a target with a
        # different warp width renders correctly instead of silently
        # mis-sizing the buffers.
        "warp_size": warp_size,
        "warps": block_threads // warp_size,
        "launch_admission": ("cuda-occupancy-cooperative/v1" if platform == "nvidia"
                             else "hexagon-sequential/v1" if platform == "hexagon" else "corex-sm-bound/v1"),
        "launch_abi_version": 2 if platform == "nvidia" else 1,
        # The launch flags a Hexagon program honors (the program word's high
        # 16 bits): bit 0 skips the next-token head, bit 2 says the embedding's
        # matrix is another session's LM head panels, bits 4-13 are a prefill
        # call's valid rows (its rows after them padding).
        **({"hexagon_launch_flags": ["skip-head/v1"]
            + (["embedding-panels/v1"] if _hexagon_embedding_panels(descriptor) else [])
            + (["valid-rows/v1"] if _hexagon_valid_rows(descriptor) else [])}
           if platform == "hexagon" else {}),
        "launch_scratch": ({
            "kind": "grid-barrier-counters/v1",
            "count": _grid_barrier_counter_slots(descriptor),
            "nbytes": 4 * _grid_barrier_counter_slots(descriptor),
            "dtype": "int32",
            "reset": "per-launch-stream",
        } if platform == "nvidia" and descriptor.get("distributed_entry") else None),
        "launch_resource_limits": {
            "max_threads_per_block": capability.max_threads_per_block,
            "max_shared_memory_bytes": capability.max_shared_memory_bytes,
            "max_registers_per_sm": capability.max_registers_per_sm,
            "compute_capability": list(getattr(capability, "compute_capability", (7, 1))),
        },
        "sme": use_sme,
        "sme_slots": CPP_SME_SLOTS,
        "sme_pad": CPP_SME_PAD,
        "qkv_tiled": CPP_QKV_TILED,
        "qkv_hoist": CPP_QKV_HOIST,
        "qkv_pair": CPP_QKV_PAIR,
        "run_load": "load_run_narrow" if CPP_NARROW_LOADS else "load_run",
        "sme_arena_elems": _sme_arena_elems(
            descriptor, block_threads // warp_size),
        "grid_total_blocks": _grid_total_blocks(descriptor),
        "grid_barrier_counter_slots": _grid_barrier_counter_slots(descriptor),
        "grid_barrier_group_bases": _barrier_group_bases(descriptor),
        "argument_types": _argument_types(descriptor, module),
    })
    from flagmega.codegen.triton.gdn_head_gates import validate_call as validate_head_gates
    for call in descriptor.get("render_calls", ()):
        validate_head_gates(call, descriptor)
    if use_sme and descriptor["sme_arena_elems"]:
        descriptor["shared_arena_reuse"] = True
        _select_attention_staging(descriptor, capability)
        shared_floats = max((
            int(call.get("cpp_attention_shared_bytes", 0)) // 4
            or (2 * int(call.get("token_tile", 0)) + 4 + block_threads)
            for call in descriptor["render_calls"] if call["family"] == "paged_attention_partial"), default=0)
        if any(call["family"] == "greedy_sample" for call in descriptor["render_calls"]):
            shared_floats = max(shared_floats, 3 * block_threads)
        descriptor["sme_arena_elems"] = max(descriptor["sme_arena_elems"], 2 * shared_floats)
        if descriptor["sme_arena_elems"] * 2 > capability.max_shared_memory_bytes:
            raise CodegenError("C++ shared arena exceeds the target per-block memory budget.")
    if not use_sme:
        descriptor["sme_arena_elems"] = 0
    return descriptor


def _select_attention_staging(descriptor, capability):
    """Prove the uniform single-query, contiguous GQA-pair staging domain.

    Four head groups share a CTA and its barriers. Pair members cooperate on
    one KV tile, so neither differing query lengths nor a split through a KV
    head's query group is legal. Other domains use the general scalar template.
    """
    if descriptor["block_threads"] != 1024 or descriptor["warp_size"] != 64:
        return

    def affine(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value, {}
        if isinstance(node, ast.Name):
            return 0, {node.id: 1}
        if isinstance(node, ast.BinOp):
            a, av = affine(node.left)
            b, bv = affine(node.right)
            if isinstance(node.op, ast.Add):
                merged = dict(av)
                for key, value in bv.items():
                    merged[key] = merged.get(key, 0) + value
                return a + b, merged
            if isinstance(node.op, ast.Mult) and not (av and bv):
                return a * b, {key: value * b for key, value in av.items()} | {
                    key: value * a for key, value in bv.items()}
        raise ValueError

    for call in descriptor["render_calls"]:
        if call["family"] != "paged_attention_partial":
            continue
        if (call["variant"] != "decode_t16" or call["token_tile"] != 16
                or call["head_dim"] != 128 or call["query_dim_stride"] != call["query_lanes"]
                or call["query_lanes"] % 4 or call["num_query_heads"] != 2 * call["num_kv_heads"]
                or tuple(call["semantic_attrs"]["layout"]) != ("seq", "head", "dim")):
            continue
        inputs = {group["formal"]: group["buffers"] for group in call["inputs"]}
        query = inputs["q"][0]["abi"]
        cache = inputs["state"][0]["abi"]
        state = call["outputs"][0]["buffers"][0]["abi"]
        shape = tuple(state["local_capacity_shape"])
        if (query["scalar_dtype"] != "bfloat16" or query["logical_shape"][0] != 1
                or cache["scalar_dtype"] != "bfloat16" or shape[0] != 1 or shape[2] != 1
                or shape[1] % 4 or call["local_capacity"] != shape[1]):
            continue
        scalar_shape = list(cache["logical_shape"])
        scalar_shape[-1] *= cache["scalar_lane_count"]
        strides, stride = [], 1
        for extent in reversed(scalar_shape):
            strides.append(stride)
            stride *= extent
        # Packed dimension strides count physical vectors; scalar lanes fill
        # the final vector. The other dimensions are scalar storage strides.
        strides[0] = cache["scalar_lane_count"]
        if tuple(reversed(strides)) != tuple(cache["scalar_storage_strides"]):
            continue
        try:
            origin, coefficients = affine(ast.parse(
                state["logical_coordinate_expressions"][1], mode="eval").body)
        except (ValueError, SyntaxError):
            continue
        if (origin % 2 or coefficients.pop("local_coord_1", 0) != 1
                or any(value % 2 for value in coefficients.values())):
            continue
        heads, tile, padding, groups = 4, 64, 32, 8
        shared_bytes = 4 * (heads * (2 * tile + 16 + 2 * groups * 128)) + (
            heads // 2 * 2 * tile * (128 + padding) * 2)
        if shared_bytes > capability.max_shared_memory_bytes:
            continue
        call["cpp_attention_staging"] = {
            "heads": heads, "token_tile": tile, "padding": padding,
            "groups": groups, "gqa": 2, "softmax_tile": 16,
            "value_buffers": 2,
        }
        call["cpp_attention_shared_bytes"] = shared_bytes


def _affine_source_walk(expression: str, variable: str) -> tuple[int, int] | None:
    """Prove an entire source expression is base + stride * local K."""
    def affine(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value, 0
        if isinstance(node, ast.Name) and node.id == variable:
            return 0, 1
        if not isinstance(node, ast.BinOp):
            raise ValueError
        a, b = affine(node.left), affine(node.right)
        if isinstance(node.op, ast.Add):
            return a[0] + b[0], a[1] + b[1]
        if isinstance(node.op, ast.Mult) and not (a[1] and b[1]):
            return a[0] * b[0], a[1] * b[0] + b[1] * a[0]
        raise ValueError
    try:
        base, stride = affine(ast.parse(expression.strip(), mode="eval").body)
        return (base, stride) if base >= 0 and base % 8 == 0 and stride > 0 else None
    except (SyntaxError, ValueError, AttributeError):
        return None


def _mark_shared_exit_barriers(descriptor):
    """Merge an exit rendezvous only when every enclosing call reaches one."""
    functions = {f["function"]: f for f in descriptor.get("device_functions", ())}
    schedules = [(None, descriptor["entry_events"]), *(
        (name, f["schedule"]["consumer_events"]) for name, f in functions.items())]

    def follows_barrier(events, index, enclosing, seen=()):
        if index + 1 < len(events):
            return events[index + 1].get("kind") == "barrier"
        if enclosing is None or enclosing in seen:
            return False
        callers = [(owner, events, i) for owner, events in schedules
                   for i, event in enumerate(events)
                   if event.get("kind") == "function_call" and event.get("callee") == enclosing]
        return bool(callers) and all(follows_barrier(events, i, owner, (*seen, enclosing))
                                     for owner, events, i in callers)

    for call in descriptor["render_calls"]:
        if not (call.get("cpp_fused_sme") or (
                call.get("family") == "dense_matmul"
                and call.get("variant") == "packed_k_major_gemv_norm_stats")):
            continue
        uses = [(owner, events, i) for owner, events in schedules
                for i, event in enumerate(events) if event.get("symbol") == call["symbol"]]
        if uses and all(follows_barrier(events, i, owner) for owner, events, i in uses):
            call["cpp_shared_exit_barrier_in_schedule"] = True


def _sme_arena_elems(descriptor: Mapping[str, object], warps: int) -> int:
    """Elements the shared SME staging arena needs, or 0 if unused.

    Sized for the largest single staging site rather than the sum: the sites
    are separated by schedule barriers, so their live staging data can share
    one allocation. The completed arena is checked against the registered
    target's per-block shared-memory budget.
    """

    if not CPP_USE_SME:
        return 0
    largest = 0
    for call in descriptor.get("render_calls", ()):
        family = call.get("family")
        slots = int(call.get("sme_slots", CPP_SME_SLOTS))
        if family == "qkv_parallel_linear":
            if call.get("cpp_fused_sme"):
                largest = max(largest, warps * 8 * 512)
            # Q, K and V stage concurrently across K even when the package
            # contains no dense/GLU site to supply an arena on their behalf.
            lane = int(call.get("k_lane") or 0)
            for output in call.get("outputs", ()):
                group = int(output.get("local_n_capacity") or 0) * lane
                if group and group % 512 == 0:
                    tiles = group // 512
                    if tiles < warps and warps % tiles == 0:
                        largest = max(
                            largest, warps * CPP_SME_SLOTS * (512 + CPP_SME_PAD))
            continue
        if family not in {"dense_matmul", "dense_matmul_glu"}:
            continue
        lane = int(call.get("weight_k_lane") or 0)
        capacity = int(call.get("local_n_capacity") or 0)
        if not lane or not capacity or not call.get("weight_group_stride"):
            continue
        group = capacity * lane
        if group % 512 or (family == "dense_matmul" and group // 512 > warps):
            # Large N may contain complete tiles plus a bounded tail.
            if family == "dense_matmul" and group >= 512:
                largest = max(largest, warps * CPP_SME_SLOTS * (512 + CPP_SME_PAD))
            continue
        tiles = group // 512
        if tiles > warps:
            continue
        # `CPP_SME_SLOTS` ring slots per projection the kernel stages.
        projections = 2 if family == "dense_matmul_glu" else 1
        if family == "dense_matmul" and tiles < warps:
            # A site whose k-group holds fewer tiles than there are warps
            # stages several groups at once instead, so that every warp owns a
            # tile: `warps // tiles` groups concurrently, `warps` tiles in all.
            # Sizing this from `tiles` alone would under-allocate the arena,
            # and an undersized arena does not fail the launch -- it silently
            # reads garbage.
            staged = (warps // tiles) * tiles
        else:
            staged = tiles
        largest = max(
            largest,
            staged * slots * projections * (512 + CPP_SME_PAD))
    return largest


def _grid_barrier_counter_slots(descriptor: Mapping[str, object]) -> int:
    """Size the generated package's grid-barrier counter array.

    Slot 0 is the whole-grid barrier. Each axis group then needs one slot per
    *instance* of that group -- the CTAs sharing a group's axes rendezvous
    independently of the CTAs at other coordinates on the axes it excludes, so
    they cannot share a counter. The instance count is the product of the mesh
    extents the group does not span.
    """

    return 1 + sum(
        instances for _, instances in _barrier_group_bases(descriptor).values()
    )


def _barrier_group_bases(
    descriptor: Mapping[str, object]
) -> dict[str, tuple[int, int]]:
    """Per-group ``(counter base, instance count)`` in the counter array.

    Groups are laid out after slot 0 in descriptor order, each occupying as
    many consecutive slots as it has instances. Without a per-group base, two
    groups' instance indices would collide and one group's arrivals would
    release the other.
    """

    hierarchy = tuple(int(value) for value in descriptor.get("mesh_hierarchy", ()))
    bases: dict[str, tuple[int, int]] = {}
    cursor = 1
    for group in descriptor.get("grid_barrier_axis_groups", ()):
        axes = {int(value) for value in group.get("axes", ())}
        instances = 1
        for axis, extent in enumerate(hierarchy):
            if axis not in axes:
                instances *= extent
        bases[str(group["key"])] = (cursor, instances)
        cursor += instances
    return bases


def _gemv_k_streams(descriptor: Mapping[str, object]) -> None:
    """Annotate each GEMV call with how many independent K streams to use.

    These kernels are latency-bound, not bandwidth-bound. A K loop with one
    dependent load chain reaches ~94 GB/s on BI-V150 against a 819 GB/s peak,
    because the generated code waits on each load before forming the next
    address. Eight independent streams over the same bytes reach ~317 GB/s.

    Measured non-factors, each confirmed in the device assembly rather than
    assumed: coalescing the lane-to-address mapping (73.7 -> 70.1 ms/token,
    noise) and widening the loads to 16 bytes (73.7 -> 71.8, noise, despite
    `dwordx4` genuinely rising from 196 to 366). So the stream count is the
    only knob here worth setting.

    Four streams is the measured optimum for the vectorized GEMV form, where
    each iteration already issues two or three 16-byte loads, so the depth that
    eight scalar streams bought is reached with less register pressure. End to
    end on the 28-layer Qwen3-1.7B batch-1 decode model at context 1:

        2 streams   24.01 ms/token
        4 streams   20.04
        8 streams   20.62
       16 streams   23.80

    The scalar form's own saturation point was eight (~317 GB/s against ~94 for
    a single dependent chain), which is why the count changed with the shape of
    the loop rather than because the earlier number was wrong.

    The stream count must *divide* the K extent. A bounds check inside the
    unrolled stream body re-serializes the loads completely -- measured 98.6
    vs 316.9 GB/s for the same 8-stream loop with and without a `break`,
    because the branch collapses the generated load cluster from 6 to 1. So
    the count is chosen to divide evenly and the guard is omitted, rather than
    emitted and relied upon to be cheap.

    The same reasoning applies to the call's own `source_active` predicate. It
    is usually just `k < k_capacity`, which the loop bound already guarantees,
    so `k_predicate_redundant` records when it can be dropped. A predicate
    that is *not* provably implied stays, and the stream count drops to 1 --
    better to lose the pipelining than to emit a branch that silently costs
    3x, or to drop a guard that was actually doing something.
    """

    import re

    for call in descriptor.get("render_calls", ()):
        if call.get("family") not in {
            "dense_matmul",
            "dense_matmul_glu",
            "qkv_parallel_linear",
        }:
            continue
        capacity = int(call.get("local_k_capacity", 0) or 0)
        prefix = {
            "dense_matmul_glu": "dense_glu",
            "qkv_parallel_linear": "qkv",
        }.get(call["family"], "dense")
        # Accept the shapes the renderers actually emit for a pure bounds
        # check, normalizing whitespace and redundant parentheses. Anything
        # else is treated as a real predicate.
        predicate = re.sub(r"\s+", "", str(call.get("source_active", "")))
        expected = {
            f"(0<(1))&(({prefix}_local_k_offsets)<({capacity}))",
            f"({prefix}_local_k_offsets)<({capacity})",
            "True",
        }
        redundant = predicate in expected
        call["k_predicate_redundant"] = redundant
        value = 4 if redundant else 1
        while value > 1 and (capacity < value * 2 or capacity % value):
            value //= 2
        call["k_streams"] = value
        lane = _weight_k_lane(call, prefix)
        call["weight_k_lane"] = lane
        block = _weight_block(call, prefix, lane, capacity)
        if block:
            call["weight_block_n"], call["weight_block_k"] = block
            stride = _weight_group_stride(call, prefix, lane)
            if stride:
                call["weight_group_stride"] = stride


def _weight_block(
    call: Mapping[str, object],
    prefix: str,
    lane: int,
    capacity: int,
) -> tuple[int, int] | None:
    """Return the packed layout's contiguous `(block_n, block_k)` tile, or None.

    `_weight_k_lane` finds the contiguous K run for one N. That run is not the
    whole contiguous region: in `k_major_n8_k16` the layout stores a whole
    `block_n x block_k` tile contiguously (8 N by 16 K = one 128-element,
    256-byte block), N-major inside it, and only then strides to the next K
    group. Knowing the tile -- not just the run -- is what lets a thread read
    `block_n * block_k` elements as a sequence of *independent* 16-byte loads.

    That distinction is the whole point. Loading one 32-byte run per iteration
    is wide but leaves a single dependent chain, which measured 30.1 ms/token
    against the narrow 8-stream loop's 21.8: this device is limited by loads in
    flight, and width alone trades that away. A whole tile is both wide *and*
    16 loads deep, so the two effects compose instead of competing.

    Derived from the call's own address formula by checking the tile identity

        offset(k0 + kl, n0 + ni) == offset(k0, n0) + ni * block_k + kl

    at several `(k0, n0)` tile origins rather than trusting the layout name, so
    a differently interleaved layout falls back to the scalar path instead of
    reading the wrong bytes.
    """

    import re

    if lane < 8 or lane % 8 or capacity <= 0 or capacity % lane:
        return None
    expression = call.get("weight_offset") or call.get("gate_weight_offset")
    if not isinstance(expression, str) or not expression:
        return None
    flat = re.sub(r"\[\s*(?:None\s*,\s*:|:\s*,\s*None)\s*\]", "", expression)

    def offset(k: int, n: int) -> int:
        return eval(  # noqa: S307 - renderer-generated integer algebra
            flat,
            {"__builtins__": {}, "tl": None},
            {f"{prefix}_global_k": k, f"{prefix}_global_n": n, "one": 1},
        )

    try:
        # Widen the N extent while the tile stays contiguous. `lane` is the K
        # extent; N grows until the next N no longer continues the block.
        block_n = 1
        while block_n < 64 and offset(0, block_n) == offset(0, 0) + block_n * lane:
            block_n *= 2
        if block_n < 2:
            return None
        # Verify the full tile identity at origins the kernel actually walks,
        # including a shard-shifted one, rather than only at (0, 0).
        for k0 in (0, lane, capacity - lane):
            for n0 in (0, block_n, block_n * 3):
                base = offset(k0, n0)
                for ni in range(block_n):
                    for kl in range(lane):
                        if offset(k0 + kl, n0 + ni) != base + ni * lane + kl:
                            return None
        return block_n, lane
    except Exception:
        return None


def _weight_group_stride(
    call: Mapping[str, object],
    prefix: str,
    lane: int,
) -> int | None:
    """Elements between consecutive K groups of the packed weight, or None.

    An SME producer stages a whole K group per transaction batch, so it needs
    the distance from one group to the next. Derived from the call's own
    address formula (the offset at `k = lane` minus the offset at `k = 0`)
    rather than from the layout name, and only accepted when the step is
    uniform across several groups -- a layout that interleaves differently
    falls back to the non-staged path instead of staging wrong bytes.
    """

    import re

    expression = call.get("weight_offset") or call.get("gate_weight_offset")
    if not isinstance(expression, str) or not expression:
        return None
    flat = re.sub(r"\[\s*(?:None\s*,\s*:|:\s*,\s*None)\s*\]", "", expression)

    def offset(k: int, n: int) -> int:
        return eval(  # noqa: S307 - renderer-generated integer algebra
            flat,
            {"__builtins__": {}, "tl": None},
            {f"{prefix}_global_k": k, f"{prefix}_global_n": n, "one": 1},
        )

    try:
        base = offset(0, 0)
        step = offset(lane, 0) - base
        if step <= 0:
            return None
        for group in range(1, 4):
            if offset(group * lane, 0) - base != group * step:
                return None
        return int(step)
    except Exception:
        return None


def _weight_k_lane(call: Mapping[str, object], prefix: str) -> int:
    """Length of the weight layout's contiguous K run, or 0 if unknown.

    This is the `k_lane` of the packed layout: the weight stores `k_lane`
    consecutive K values for one N, and the N groups follow each other, so the
    payload slot `s` maps to `(n = s / k_lane, k = s % k_lane)` and consecutive
    slots are consecutive addresses.

    Walking that order is what makes adjacent *threads* read adjacent
    addresses. Walking the logical `(n, k)` order instead -- one thread per N,
    stepping K -- puts adjacent threads one whole run apart, which is the
    32 KB-strided scatter the Triton backend's own notes identify as the
    difference between ~16-25 GB/s and full bandwidth (ITERATION.md Trial 79).

    Measured from the call's own address formula rather than assumed: the ABI's
    innermost stride for these buffers is 128, not 1, so the run length is a
    property of the formula and not of any single ABI axis.
    """

    import re

    expression = call.get("weight_offset") or call.get("gate_weight_offset")
    if not isinstance(expression, str) or not expression:
        return 0
    flat = re.sub(r"\[\s*(?:None\s*,\s*:|:\s*,\s*None)\s*\]", "", expression)

    def offset(k: int, n: int) -> int:
        return eval(  # noqa: S307 - renderer-generated integer algebra
            flat,
            {"__builtins__": {}, "tl": None},
            {f"{prefix}_global_k": k, f"{prefix}_global_n": n, "one": 1},
        )

    try:
        base = offset(0, 0)
        run = 1
        while run < 64 and offset(run, 0) == base + run:
            run *= 2
        if run < 2:
            return 0
        # The payload order only holds if the next N group begins exactly where
        # this one ends. Verify rather than assume; a layout that interleaves
        # differently keeps the logical-order path.
        if offset(0, 1) != base + run:
            return 0
        return run
    except Exception:
        return 0


def _argument_types(
    descriptor: Mapping[str, object], module: IRModule
) -> dict[str, dict[str, object]]:
    """Resolve the C++ element type of every generated pointer parameter.

    A Triton kernel parameter arrives already typed: the JIT reads the dtype
    off the tensor for an external buffer, and a byte pool carries an explicit
    ``.to(tl.pointer_type(...))`` cast in the renderer's own pointer
    expressions. C++ has neither, so the element type has to come from
    somewhere -- and the only authority on it is the buffer plan.

    This reads it back out of the call and runtime ABIs: every buffer binding names the
    runtime argument it resolves against and the scalar dtype it views that
    argument with. Pooled storage keeps its byte-pointer parameter, because
    the renderer's cast already retypes it at each use. A non-pooled argument
    viewed through two different dtypes raises rather than picking one.

    An unresolved argument also raises. An earlier revision defaulted to
    ``unsigned char *``, which compiled cleanly and then read a bf16 buffer
    one byte at a time -- wrong results, no diagnostic. There is no safe
    default here, so there is none.
    """

    from flagmega.codegen.cpp.expressions import cpp_scalar_type
    from flagmega.codegen.triton.call_abi import describe_local_buffer_abi
    from flagmega.codegen.triton.runtime_binding import describe_function_runtime_binding
    from flagmega.ir import verify_buffer_plan

    byte_pointer = "unsigned char"
    resolved: dict[str, dict[str, object]] = dict(descriptor.get("native_argument_types", {}))

    def record(argument: str, abi: Mapping[str, object]) -> None:
        storage = str(abi.get("storage"))
        spelling = (
            byte_pointer
            if bool(abi.get("pooled", False))
            or storage in {"rdata", "workspace"}
            else cpp_scalar_type(str(abi.get("scalar_dtype")))
        )
        # A compile-time/runtime scalar is passed by value; every other
        # argument is a pointer into a buffer.
        entry = {"type": spelling, "pointer": storage != "scalar"}
        previous = resolved.setdefault(argument, entry)
        if previous != entry:
            raise CodegenError(
                f"Runtime argument {argument!r} is viewed as both "
                f"{previous} and {entry}; the C++ backend cannot give it one "
                "parameter type.",
                stage=module.stage,
            )

    # `render_calls` is every call in the package, from the entry and from each
    # reusable device function, with each buffer binding naming the formal of
    # its own enclosing function. Reading it covers device-function parameters
    # as well as entry parameters.
    for call in descriptor.get("render_calls", ()):
        # `parameters` holds the kernel's non-buffer template parameters; only
        # inputs and outputs carry buffer bindings.
        for group in (*call.get("inputs", ()), *call.get("outputs", ())):
            for buffer in group.get("buffers", ()):
                abi = buffer.get("abi")
                argument = buffer.get("runtime_argument")
                if isinstance(abi, Mapping) and isinstance(argument, str) and argument:
                    record(argument, abi)
    # A reference or bank field can enter only through a reusable function,
    # or remain an unused external parameter. Its typed physical buffer still
    # belongs to the runtime signature even when no kernel consumes it here.
    # Resolve those roots through the same binding/BufferPlan authority used
    # by source scheduling, without inventing a byte-pointer fallback.
    plan = verify_buffer_plan(module)
    root_binding = descriptor.get("runtime_binding")
    bindings = [root_binding if isinstance(root_binding, Mapping) else
                describe_function_runtime_binding(module)]
    bindings.extend(describe_function_runtime_binding(module, function_name=str(function["function"]))
                    for function in descriptor.get("device_functions", ()))
    for binding in bindings:
        for value in binding.get("values", ()):
            argument, buffer_id = value.get("runtime_argument"), value.get("buffer")
            if isinstance(argument, str) and argument and buffer_id in plan.buffer_map:
                record(argument, describe_local_buffer_abi(plan.buffer_map[buffer_id], plan))
        for pool in binding.get("pools", ()):
            # Runtime pools are explicit byte allocations. Their scalar views
            # are supplied at each use, independently of any external dtype.
            if pool.get("storage") not in plan.memory_space_map:
                raise CodegenError("C++ runtime pool has no physical memory-space contract.", stage=module.stage)
            record(str(pool["name"]), {"storage": pool["storage"], "pooled": True})
    required = [
        *(str(name) for name in descriptor.get("signature_arguments", ())),
        *(
            str(name)
            for function in descriptor.get("device_functions", ())
            for name in function.get("signature_arguments", ())
        ),
    ]
    types: dict[str, dict[str, object]] = {}
    for name in required:
        if name not in resolved:
            raise CodegenError(
                f"C++ codegen cannot type argument {name!r}: no kernel call "
                "or runtime signature binds it to a physical buffer ABI.",
                stage=module.stage,
            )
        types[name] = resolved[name]
    return types


def render_cpp_package(
    descriptor: Mapping[str, object], renderer_version: str
) -> str:
    if descriptor.get("cpp_programs"):
        from .programs import render_program_package
        return render_program_package(descriptor, renderer_version)
    context = {**descriptor, "renderer_version": renderer_version}
    return CppTemplateRegistry().render("module.cpp.jinja", context)


def _grid_total_blocks(descriptor: Mapping[str, object]) -> int:
    grid = descriptor.get("grid")
    if not isinstance(grid, (tuple, list)) or len(grid) != 3:
        raise CodegenError("C++ package descriptor has no three-dimensional grid.")
    total = 1
    for extent in grid:
        total *= int(extent)
    return total


def _reject_unsupported_constructs(
    descriptor: Mapping[str, object], module: IRModule
) -> None:
    """Fail on descriptor features the C++ templates do not implement yet.

    Each of these is a real feature of the Triton backend, not a corner case,
    and each would silently change behavior if ignored: a dropped fusion
    epilogue computes the wrong value, a dropped warp-specialized pipeline
    computes the right value by the wrong schedule, and a dropped host tensor
    descriptor reads unbound memory. Raising keeps "compiled with the C++
    backend" an honest statement about what the source does.
    """

    if descriptor.get('programs'):
        raise CodegenError(
            'The C++ backend does not implement separate kernel programs and their per-program execution meshes.',
            stage=module.stage,
        )
    unsupported_encodings = tuple(
        str(call.get("call"))
        for call in descriptor.get("render_calls", ())
        if ((call.get("family") in {"block_fp8", "matmul_glu", "interleaved_projection"}
             and call.get("weight_encoding") not in {"IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"})
            or (call.get("family") == "embedding"
                and call.get("weight_encoding") not in {None, "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}))
    )
    if unsupported_encodings:
        raise CodegenError(
            "C++ kernels do not implement the weight encoding on call(s) "
            f"{list(unsupported_encodings)}.", stage=module.stage)
    for call in descriptor.get("render_calls", ()):
        if call.get("family") == "matmul_glu" and any(
                call.get(key) not in (None, "None") for key in ("gate_clamp_max", "up_clamp")):
            raise CodegenError("C++ native GLU does not implement projection clamps.", stage=module.stage)
        if (call.get("family") == "gdn_recurrent"
                and (call.get("b_weight_encoding") or call.get("a_weight_encoding"))
                and int(call.get("projection_dim", 0)) % 256):
            raise CodegenError("C++ packed projection requires a whole number of 256-element blocks.",
                               stage=module.stage)
    if descriptor.get("pipeline_schedule") is not None:
        raise CodegenError(
            "The C++ backend does not implement warp-specialized "
            "producer/consumer pipelines; compile this model without the "
            "SMEM pipeline implementations or use the Triton backend.",
            stage=module.stage,
        )
    # A device function whose schedule has only consumer events is an ordinary
    # reusable function -- the whole CTA runs its body. One with producer or
    # auxiliary events is warp-specialized and needs the pipeline machinery
    # rejected above, so check per function rather than rejecting the list.
    specialized = tuple(
        str(function.get("symbol"))
        for function in descriptor.get("device_functions", ())
        if function.get("schedule", {}).get("producer_events")
        or function.get("schedule", {}).get("auxiliary_events")
    )
    if specialized:
        raise CodegenError(
            "The C++ backend does not implement warp-specialized device "
            f"function(s) {list(specialized)}.",
            stage=module.stage,
        )
    if descriptor.get("host_tensor_descriptor_specs"):
        raise CodegenError(
            "The C++ backend does not implement host tensor descriptors "
            "(TMA-style descriptor arguments).",
            stage=module.stage,
        )
    from flagmega.codegen.cpp.fusion import validate_call
    for call in descriptor.get("render_calls", ()):
        validate_call(call)


def render_cpp_source_package(
    module: IRModule,
    output_dir: str | Path,
    *,
    dumper: Dumper | None = None,
    cpp_operator_profile: str | None = None,
) -> dict[str, object]:
    """Write one generated ``generated_kernels.cpp`` and describe it."""

    verify_module(
        module,
        expected_stage="bufferized_tir",
        expected_dialect="bufferized_tir",
    )
    verify_buffer_plan(module)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    descriptor = describe_cpp_package(module)
    if cpp_operator_profile is not None:
        from flagmega.codegen.cpp.operator_profile import configure_descriptor
        descriptor = configure_descriptor(descriptor, cpp_operator_profile)
    source = render_cpp_package(descriptor, CPP_RENDERER_VERSION)
    source_path = destination / "generated_kernels.cpp"
    source_path.write_text(source, encoding="utf-8", newline="\n")
    package = {
        "renderer": CPP_RENDERER_VERSION,
        "renderer_spec": "bufferized-tir-cpp",
        "kind": "tir_call_graph_cpp/v1",
        "source": source_path.name,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "symbol": descriptor["symbol"],
        "grid": descriptor["grid"],
        "block_threads": descriptor["block_threads"],
        "dynamic_argument_indices": descriptor.get(
            "dynamic_argument_indices", ()
        ),
        **{
            key: value
            for key, value in descriptor.items()
            if key not in {
                "symbol",
                "grid",
                "kernel_templates",
                "kernel_template_specs",
                "render_calls",
                "entry_events",
                "entry_template",
                "block_threads",
            }
        },
    }
    if dumper is not None:
        from flagmega.codegen.triton.diagnostics import (
            dump_codegen,
            dump_schedules,
        )

        dump_schedules(module, dumper)
        dump_codegen(module, package, source, dumper)
    return package


__all__ = [
    "CPP_BLOCK_THREADS",
    "CPP_PACKAGE_DESCRIPTOR_SCHEMA",
    "CPP_RENDERER_VERSION",
    "describe_cpp_package",
    "render_cpp_package",
    "render_cpp_source_package",
]
