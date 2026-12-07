# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Text generation over FlagMega artifacts on a Hexagon cDSP (FastRPC).

The decoder may be split into pipelined artifacts (importer ``part`` prefix /
suffix) when one DSP session cannot map every weight: each artifact runs in
its own cDSP session and the hidden state passes between them. Every buffer
is dmabuf shared with the DSP; a token is one synchronous launch per part.
Prefill: with prefill artifacts (importer execution_phase="prefill", one
chunk of tokens per call, the same layer split) each part's decode and
prefill programs are one DSP library (libflagmega_programs.so in the first
prefill set's artifact, codegen.cpp.build.build_hexagon_program_library:
the decode source, then one source per set) in one session, on one rdata
buffer and the same state buffers, so a prompt streams the weights once per
chunk. Several sets of different chunk sizes cover a prompt with the largest
chunks that fit; the prompt's last token (whose logits are sampled) and
whatever no chunk covers run on the decode parts.
Without them prefill is a token scan of the one-token entries. The recurrent
(GDN) state cannot be rewound, so a rewind to a shorter prefix resets the
sessions and replays that prefix.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from .sampling import SamplingConfig, sample_logits

SOURCE_LAYOUT = "sha256-source-layout/v1"


def read_rdata(artifact, manifest, view, module=None):
    """Write an artifact's readonly pool into view (host-mapped uint8 bytes).

    A source-layout index (rdata index v5: a GGUF or safetensors build records
    its weights as checkpoint byte ranges and leaves them as holes in the
    image) is fused from the artifact's source snapshots, verified first, as
    FlagMega's other runtimes load it (runtime/source_rdata.load_source_rdata).
    """
    from flagmega.artifacts import read_rdata_index
    assets = Path(artifact) / "assets"
    if read_rdata_index(assets).get("digest_kind") != SOURCE_LAYOUT:
        with open(Path(artifact) / manifest["rdata"]["image"], "rb") as image:
            image.readinto(memoryview(view.numpy()))
        return
    from flagmega.artifacts import load_artifact, verify_rdata
    from flagmega.runtime.source_rdata import load_source_rdata
    if module is None:
        _, module = load_artifact(artifact, verify_rdata_payload=False)
    index = verify_rdata(assets, module=module, segment=0, reuse_source_proofs=True)
    size = int(index["segment_nbytes"])
    if int(index.get("chip_count", 1)) != 1 or size > view.numel():
        raise ValueError(f"{artifact}: its rdata ({size} bytes, {index.get('chip_count')} chips) does not fit "
                         f"the {view.numel()}-byte pool")
    load_source_rdata(assets, index, module, chip=0, device="cpu", pool=view.narrow(0, 0, size))


def _state_tensors(ref_type, paged_state=None):
    """Host tensors for one RefType entry parameter, in field order.

    The paged-attention reference gets its initial cache bookkeeping (block
    table, sequence lengths, ...); every other state starts at zero, stored as
    raw bytes of the packed field type (vector lanes included)."""
    import torch
    tensors = []
    for field_name, field_type in ref_type.fields:
        if paged_state is not None:
            tensors.append(getattr(paged_state, field_name))
            continue
        dtype = field_type.dtype
        lanes = 1
        if hasattr(dtype, "lanes"):
            for lane in dtype.lanes:
                lanes *= int(lane)
            dtype = dtype.elem_type
        elements = lanes
        for extent in field_type.shape:
            elements *= int(extent.fixed_value)
        tensors.append(torch.zeros(elements, dtype=getattr(torch, dtype.value)))
    return tensors


def _local_type(value_type):
    return getattr(value_type, "tensor", value_type)


class HexagonPart:
    """One artifact in one cDSP session: its states, results and pools in dmabuf."""

    def __init__(self, index, artifact, library, shared_states=None, program=0, session=None, rdata_buffer=None,
                 shared_pools=None, rdata_preloaded=False):
        """``shared_states``: another part over the same layers whose state
        buffers, rdata buffer (when this artifact's rdata is a byte prefix of
        its) and session this part uses: ``program`` of that part's
        multi-program library. ``session``: an open session (another part's)
        whose library holds this part as ``program``, with this part's own
        states and rdata (several layer ranges in one cDSP process, each rdata
        its own mapping). rdata_buffer: a buffer of session already
        allocated for this part's rdata pool (a caller mapping every part's
        rdata before any state, so large states cannot split the address
        regions the rdata mappings need)."""
        import torch
        from flagmega.artifacts import load_artifact
        from flagmega.ir import RefType
        from flagmega.ir.ops.nn._paged_attention_state import (
            create_paged_attention_state, paged_attention_state_config_from_type)
        from flagmega.runtime.device.hexagon import HexagonSession

        artifact = Path(artifact)
        manifest, module = load_artifact(artifact, verify_rdata_payload=False)
        if manifest.get("target") != "hexagon-v73" or manifest.get("codegen_backend") != "cpp":
            raise ValueError(f"{artifact} is not a hexagon-v73 C++ artifact.")
        binding = manifest["codegen"]["runtime_binding"]
        signature = list(binding["signature"])
        pools = {pool["name"]: pool for pool in binding["pools"]}
        entry = module.function_map[module.entry]
        # One participant: a distributed value is its whole tensor.
        parameter_types = [_local_type(module.node_map[p].type) for p in entry.parameters]
        host, position, self.capacity, ref_names = {}, 0, None, []
        for value_type in parameter_types:
            is_state = isinstance(value_type, RefType)
            if is_state:
                paged = None
                if value_type.name == "paged_attention_kv_cache":
                    config = paged_attention_state_config_from_type(value_type)
                    paged, self.capacity = create_paged_attention_state(config), config.max_sequence_length
                tensors = _state_tensors(value_type, paged)
            else:
                dtype = getattr(torch, value_type.dtype.value)
                tensors = [torch.zeros(tuple(d.fixed_value for d in value_type.shape), dtype=dtype)]
            for tensor in tensors:
                host[signature[position]] = tensor
                if is_state:
                    ref_names.append(signature[position])
                position += 1
        # States are updated in place; the remaining outputs are the results.
        outputs = [t for t in (_local_type(module.node_map[v].type) for v in entry.outputs)
                   if not isinstance(t, RefType)]
        self.results = [name for name in signature[position:] if name not in pools]
        if len(self.results) != len(outputs):
            raise ValueError(f"{artifact}: signature {signature} does not match {len(outputs)} entry outputs.")
        for name, value_type in zip(self.results, outputs):
            host[name] = torch.zeros(tuple(d.fixed_value for d in value_type.shape),
                                     dtype=getattr(torch, value_type.dtype.value))
        self.first_name = signature[0]
        self.metadata, self.manifest, self.artifact = module.metadata, manifest, artifact
        state_names = set(ref_names)
        if "last_row" in host:  # a last_logits prefill suffix: the head reads this row of the chunk
            host["last_row"].fill_(int(module.metadata.get("tokens_per_call", 1)) - 1)
        if shared_states is not None:
            if set(shared_states._initial) != state_names:
                raise ValueError(f"{artifact}: its state arguments differ from the part it shares them with.")
            for name in state_names:
                if tuple(shared_states.views[name].shape) != tuple(host[name].shape) \
                        or shared_states.views[name].dtype != host[name].dtype:
                    raise ValueError(f"{artifact}: state {name!r} differs from the shared part's.")
        # A shared state is reset by its owner.
        self._initial = {} if shared_states is not None else {name: host[name].clone() for name in state_names}
        self.program = program
        self._prefix_rdata = set()  # rdata digests verified as a prefix of this part's
        self._owns_session = shared_states is None and session is None
        if session is not None and shared_states is not None:
            raise ValueError("A part takes either shared_states or a session, not both.")
        self.session = (session if session is not None else
                        HexagonSession(library, session=index) if shared_states is None else shared_states.session)
        shared_rdata = None
        if shared_states is not None and "rdata" in pools and "rdata" in shared_states._signature:
            owner = shared_states.views["rdata"]
            nbytes = int(pools["rdata"]["nbytes"])
            # Prefill sets of one layer split carry the same rdata image: compare it once.
            digest = (manifest["rdata"].get("sha256"), manifest["rdata"].get("nbytes"))
            owner_rdata = shared_states.manifest.get("rdata", {})
            owner_digest = (owner_rdata.get("sha256"), owner_rdata.get("nbytes"))
            if digest[0] is not None and digest == owner_digest:
                shared_states._prefix_rdata.add(digest)
            elif digest[0] is None or digest not in shared_states._prefix_rdata:
                from flagmega.artifacts import read_rdata_index
                index = read_rdata_index(artifact / "assets")
                if index.get("digest_kind") == SOURCE_LAYOUT:
                    import torch
                    fused = torch.zeros(int(index["segment_nbytes"]), dtype=torch.uint8)
                    read_rdata(artifact, manifest, fused, module)
                    mine = fused.numpy().tobytes()
                else:
                    with open(artifact / manifest["rdata"]["image"], "rb") as image:
                        mine = image.read()
                if len(mine) > owner.numel() or mine != owner[:len(mine)].numpy().tobytes():
                    raise ValueError(f"{artifact}: its rdata is not a prefix of the shared part's.")
                shared_states._prefix_rdata.add(digest)
            if nbytes > owner.numel():
                raise ValueError(f"{artifact}: its rdata pool exceeds the shared part's.")
            shared_rdata = shared_states.buffer("rdata"), owner
        self.views, self.arguments, self._signature = {}, [], signature
        allocated = {}
        try:
            # The rdata pool first: one session maps at most ~1.9 GB contiguously,
            # and earlier small mappings fragment that address space.
            for name in sorted(signature, key=lambda name: name != "rdata"):
                pool = pools.get(name)
                if shared_states is not None and name in state_names:
                    buffer = shared_states.buffer(name)
                    view = shared_states.views[name]
                elif shared_rdata is not None and name == "rdata":
                    buffer, view = shared_rdata
                elif pool is None:
                    value = host[name]
                    buffer = self.session.allocate(value.numel() * value.element_size())
                    view = buffer.tensor(value.dtype, tuple(value.shape))
                    view.copy_(value)
                else:
                    if rdata_buffer is not None and pool["storage"] == "rdata":
                        buffer = rdata_buffer
                    elif shared_pools is not None and pool["storage"] in shared_pools:
                        buffer = shared_pools[pool["storage"]]
                    else:
                        buffer = self.session.allocate(int(pool["nbytes"]))
                    view = buffer.tensor()
                    if pool["storage"] == "rdata":
                        if not rdata_preloaded:
                            read_rdata(artifact, manifest, view, module)
                    elif shared_pools is None or pool["storage"] not in shared_pools:
                        view.zero_()
                self.views[name] = view
                allocated[name] = buffer
            self.arguments = [(allocated[name], 0) for name in signature]
            # Only the input and the results cross to the host per token; the
            # weights, pools and states stay device-only between launches.
            for (buffer, _), name in zip(self.arguments, signature):
                pool = pools.get(name)
                shared = (shared_states is not None and (name in state_names or name == "rdata")) or (
                    shared_pools is not None and pool is not None and pool["storage"] in shared_pools)
                # last_row stays host-visible: a padded prefill chunk sets it per call.
                if name != self.first_name and name not in self.results and name != "last_row" and not shared:
                    self.session.set_host_access(buffer, False)
        except BaseException:
            if self._owns_session:
                self.session.close()
            raise
        self.dsp_us = self.host_us = 0.0

    def buffer(self, name):
        return self.arguments[self._signature.index(name)][0]

    def run(self, first, flags=0, valid=None):
        """One launch; returns the result views (aliasing the dmabuf memory). ``valid``: of a prefill
        chunk's rows, the leading ones that are prompt tokens (the rest are padding, launch flags 4-13)."""
        self.views[self.first_name].copy_(first.reshape(self.views[self.first_name].shape))
        rows = int(self.metadata.get("tokens_per_call", 1))
        if valid is not None and valid != rows:
            if not 0 < valid < rows or valid > 0x3ff:
                raise ValueError(f"{valid} valid rows of a {rows}-row call.")
            flags = int(flags) | (int(valid) << 4)
        if "last_row" in self.views:
            self.views["last_row"].fill_((rows if valid is None else int(valid)) - 1)
        status, dsp_us, host_us = self.session.launch(self.arguments, self.program | (int(flags) << 16))
        if status:
            raise RuntimeError(f"Hexagon entry returned {status}.")
        self.dsp_us, self.host_us = dsp_us, host_us
        return [self.views[name] for name in self.results]

    def reset(self):
        buffers = {name: buffer for (buffer, _), name in zip(self.arguments, self._signature)}
        for name, value in self._initial.items():
            self.session.set_host_access(buffers[name], True)
            self.views[name].copy_(value)
            self.session.set_host_access(buffers[name], False)

    def close(self):
        if self._owns_session:
            self.session.close()


def _wire_session_chains(chain):
    """Group consecutive parts sharing a HexagonSession into zero-copy chained runs.

    For adjacent parts (prev, nxt) in the same session, aliases nxt's input hidden
    buffer directly to prev's output hidden buffer and marks it device-only so
    intermediate hidden states never cross CPU cache or FastRPC boundaries."""
    runs = []
    for part in chain:
        if runs and runs[-1][-1].session is part.session:
            prev = runs[-1][-1]
            if len(prev.results) == 1:
                out_name = prev.results[0]
                in_name = part.first_name
                if (prev.views[out_name].shape == part.views[in_name].shape
                        and prev.views[out_name].dtype == part.views[in_name].dtype):
                    out_buf = prev.buffer(out_name)
                    old_in_buf = part.buffer(in_name)
                    in_idx = part._signature.index(in_name)
                    part.arguments[in_idx] = (out_buf, 0)
                    part.views[in_name] = prev.views[out_name]
                    if old_in_buf is not out_buf:
                        part.session.free(old_in_buf)
                    part.session.set_host_access(out_buf, False)
                    runs[-1].append(part)
                    # Ping-pong reuse of dead intermediate hidden buffers across sequential parts
                    # (p2.out reuses p0.out while reading p1.out), saving (N-2) hidden dmabufs.
                    if (len(runs[-1]) >= 3 and part is not chain[-1] and len(part.results) == 1):
                        prev2 = runs[-1][-3]
                        p_out = part.results[0]
                        p2_out = prev2.results[0]
                        if (prev2.views[p2_out].shape == part.views[p_out].shape
                                and prev2.views[p2_out].dtype == part.views[p_out].dtype):
                            reuse_buf = prev2.buffer(p2_out)
                            old_out_buf = part.buffer(p_out)
                            if reuse_buf is not out_buf and old_out_buf is not reuse_buf:
                                out_idx = part._signature.index(p_out)
                                part.arguments[out_idx] = (reuse_buf, 0)
                                part.views[p_out] = prev2.views[p2_out]
                                part.session.free(old_out_buf)
                    continue
        runs.append([part])
    return runs


def _run_pipeline_chain(runs, first, flags=0, valid=None):
    """Execute a chain of HexagonPart runs, using session.launch_chain for multi-part runs."""
    value = first
    rest = ()
    for run in runs:
        if len(run) == 1:
            value, *rest = run[0].run(value, flags, valid=valid)
            continue
        p0 = run[0]
        p0.views[p0.first_name].copy_(value.reshape(p0.views[p0.first_name].shape))
        segments = []
        for p in run:
            rows = int(p.metadata.get("tokens_per_call", 1))
            p_flags = int(flags)
            if valid is not None and valid != rows:
                if not 0 < valid < rows or valid > 0x3ff:
                    raise ValueError(f"{valid} valid rows of a {rows}-row call.")
                p_flags |= int(valid) << 4
            if "last_row" in p.views:
                p.views["last_row"].fill_((rows if valid is None else int(valid)) - 1)
            segments.append((p.arguments, p.program | (p_flags << 16)))
        status, dsp_us, host_us = p0.session.launch_chain(segments)
        if status:
            raise RuntimeError(f"Hexagon chained entry returned {status}.")
        for p in run:
            p.dsp_us = 0.0
            p.host_us = 0.0
        p0.dsp_us, p0.host_us = dsp_us, host_us
        last = run[-1]
        outputs = [last.views[name] for name in last.results]
        value, *rest = outputs
    return value, rest


class HexagonPipelineBackend:
    """The serving backend interface (append/sample/rewind/reset/info/close) on cDSP sessions."""

    def __init__(self, parts, *, prefill=(), session_groups=None, sampling=SamplingConfig()):
        """``parts``: pipelined artifact directories in order, or (artifact, library)
        pairs; ``prefill``: optional prefill chunk artifacts, one per part, or
        several such sets (one chunk size each). ``session_groups``: optional
        partition of part indices sharing one cDSP session each (e.g. ``[[0, 1], [2, 3]]``
        or ``[(lib_path, [0, 1]), ...]``); within a group of k parts, the shared
        multi-program library links [decode_0..decode_{k-1}, prefill0_0..prefill0_{k-1}, ...],
        maps all rdata pools before any states, and chains consecutive parts in one FastRPC call."""
        import torch
        from flagmega.runtime.device.hexagon import HexagonSession

        started = time.perf_counter()
        self.parts = []
        self._owned_sessions = []
        prefill = list(prefill)
        sets = [prefill] if prefill and isinstance(prefill[0], (str, Path)) else [list(s) for s in prefill]
        try:
            if any(len(artifacts) != len(parts) for artifacts in sets):
                raise ValueError("Prefill artifacts must match the decode parts one to one.")
            parsed_parts = [
                (Path(p), None) if isinstance(p, (str, Path)) else (Path(p[0]), Path(p[1]) if p[1] is not None else None)
                for p in parts
            ]
            if session_groups is None:
                # Default: one cDSP session per part (existing behavior).
                for index, (artifact, library) in enumerate(parsed_parts):
                    if sets:
                        library = Path(sets[0][index]) / "libflagmega_programs.so"
                        if not library.is_file():
                            raise ValueError(f"{library} is missing: build it with build_hexagon_program_library "
                                             "from the decode and prefill sources.")
                    if library is None:
                        manifest = json.loads((artifact / "artifact.json").read_text())
                        library = artifact / manifest["codegen"]["library"]
                    self.parts.append(HexagonPart(index, artifact, library))
                self.prefill_sets = {}
                for number, artifacts in enumerate(sets):
                    chain = [HexagonPart(index, artifact, None, shared_states=self.parts[index], program=1 + number)
                             for index, artifact in enumerate(artifacts)]
                    chunks = {int(p.metadata.get("tokens_per_call", 1)) for p in chain}
                    self.prefill_sets.setdefault(chunks.pop() if len(chunks) == 1 else 0, []).append(chain)
            else:
                # Multi-part shared-session mode: pre-allocate all rdata per session before states!
                normalized_groups = []
                covered = []
                for g in session_groups:
                    if (isinstance(g, tuple) and len(g) == 2
                            and isinstance(g[0], (str, Path)) and not isinstance(g[1], (str, Path))):
                        g_lib, g_indices = Path(g[0]), [int(i) for i in g[1]]
                    else:
                        g_lib, g_indices = None, [int(i) for i in g]
                    if not g_indices:
                        raise ValueError("Each session group must contain at least one part index.")
                    normalized_groups.append((g_lib, g_indices))
                    covered.extend(g_indices)
                if sorted(covered) != list(range(len(parsed_parts))):
                    raise ValueError(f"session_groups must partition part indices 0..{len(parsed_parts) - 1}, got {covered}.")

                built_parts = [None] * len(parsed_parts)
                group_pos = {}  # part_index -> (group_size, local_index)
                group_shared_pools = {}
                for g_idx, (g_lib, g_indices) in enumerate(normalized_groups):
                    if g_lib is None:
                        first_art, first_lib = parsed_parts[g_indices[0]]
                        if first_lib is not None:
                            g_lib = first_lib
                        elif sets:
                            g_lib = Path(sets[0][g_indices[0]]) / "libflagmega_programs.so"
                        else:
                            manifest = json.loads((first_art / "artifact.json").read_text())
                            g_lib = first_art / manifest["codegen"]["library"]
                    if not Path(g_lib).is_file():
                        raise ValueError(f"Shared session library {g_lib} is missing.")
                    sess = HexagonSession(str(g_lib), session=g_idx)
                    self._owned_sessions.append(sess)
                    # Pre-allocate every part's rdata buffer first so states cannot fragment DSP VA space.
                    # Under FLAGMEGA_HEXAGON_DELAYED_MMAP=1, load & switch each rdata to delayed-mmap
                    # before allocating any persistent scratch/state buffers so the 32-bit cDSP VA window
                    # stays completely unfragmented for the largest part (e.g. 1.55 GB Q6_K/MoE parts).
                    rdata_bufs = {}
                    rdata_preloaded = False
                    if os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") != "1":
                        for idx in g_indices:
                            artifact = parsed_parts[idx][0]
                            manifest = json.loads((artifact / "artifact.json").read_text())
                            pools = {p["name"]: p for p in manifest["codegen"]["runtime_binding"]["pools"]}
                            if "rdata" in pools:
                                rdata_bufs[idx] = sess.allocate(int(pools["rdata"]["nbytes"]))
                    else:
                        rdata_preloaded = True
                        for idx in g_indices:
                            artifact = parsed_parts[idx][0]
                            manifest = json.loads((artifact / "artifact.json").read_text())
                            pools = {p["name"]: p for p in manifest["codegen"]["runtime_binding"]["pools"]}
                            if "rdata" in pools:
                                buf = sess.allocate(int(pools["rdata"]["nbytes"]))
                                read_rdata(artifact, manifest, buf.tensor())
                                sess.set_host_access(buf, False)
                                rdata_bufs[idx] = buf
                    # Share sequential scratch pools (workspace, block_local_data) across all parts in the same session!
                    shared_pools = None
                    if os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") == "1":
                        max_scratch = {}
                        for idx in g_indices:
                            arts = [parsed_parts[idx][0]] + [Path(s[idx]) for s in sets]
                            for art in arts:
                                m = json.loads((art / "artifact.json").read_text())
                                for p in m["codegen"]["runtime_binding"]["pools"]:
                                    st = p["storage"]
                                    if st in ("workspace", "block_local_data"):
                                        max_scratch[st] = max(max_scratch.get(st, 0), int(p["nbytes"]))
                        shared_pools = {}
                        for st, nb in max_scratch.items():
                            buf = sess.allocate(nb)
                            buf.tensor().zero_()
                            sess.set_host_access(buf, False)
                            shared_pools[st] = buf
                    for local_i, idx in enumerate(g_indices):
                        artifact = parsed_parts[idx][0]
                        built_parts[idx] = HexagonPart(
                            idx, artifact, None, program=local_i, session=sess,
                            rdata_buffer=rdata_bufs.get(idx), shared_pools=shared_pools,
                            rdata_preloaded=rdata_preloaded)
                        group_pos[idx] = (len(g_indices), local_i)
                        group_shared_pools[idx] = shared_pools
                self.parts = built_parts
                self.prefill_sets = {}
                for number, artifacts in enumerate(sets):
                    chain = []
                    for index, artifact in enumerate(artifacts):
                        g_size, local_i = group_pos[index]
                        prog = (1 + number) * g_size + local_i
                        part = HexagonPart(
                            index, artifact, None, shared_states=self.parts[index],
                            program=prog, shared_pools=group_shared_pools.get(index))
                        # Incrementally free duplicate in/out hidden dmabufs as parts are built so
                        # multi-part prefill chains never spike 25+ MB of transient MCDM dmabuf!
                        if chain and chain[-1].session is part.session and len(chain[-1].results) == 1:
                            prev = chain[-1]
                            out_name, in_name = prev.results[0], part.first_name
                            if (prev.views[out_name].shape == part.views[in_name].shape
                                    and prev.views[out_name].dtype == part.views[in_name].dtype):
                                out_buf = prev.buffer(out_name)
                                old_in_buf = part.buffer(in_name)
                                part.arguments[part._signature.index(in_name)] = (out_buf, 0)
                                part.views[in_name] = prev.views[out_name]
                                if old_in_buf is not out_buf:
                                    part.session.free(old_in_buf)
                                part.session.set_host_access(out_buf, False)
                                if len(chain) >= 2 and index + 1 < len(artifacts) and len(part.results) == 1:
                                    prev2 = chain[-2]
                                    p_out, p2_out = part.results[0], prev2.results[0]
                                    if (prev2.session is part.session and len(prev2.results) == 1
                                            and prev2.views[p2_out].shape == part.views[p_out].shape
                                            and prev2.views[p2_out].dtype == part.views[p_out].dtype):
                                        reuse_buf = prev2.buffer(p2_out)
                                        old_out_buf = part.buffer(p_out)
                                        if reuse_buf is not out_buf and old_out_buf is not reuse_buf:
                                            part.arguments[part._signature.index(p_out)] = (reuse_buf, 0)
                                            part.views[p_out] = prev2.views[p2_out]
                                            part.session.free(old_out_buf)
                        chain.append(part)
                    chunks = {int(p.metadata.get("tokens_per_call", 1)) for p in chain}
                    self.prefill_sets.setdefault(chunks.pop() if len(chunks) == 1 else 0, []).append(chain)
        except BaseException:
            for part in [*self.parts, *(p for c in getattr(self, "prefill_sets", {}).values() for ch in c for p in ch)]:
                if part is not None:
                    part.close()
            for sess in self._owned_sessions:
                sess.close()
            raise
        layers_of = lambda part: tuple(part.metadata.get("imported_layer_indices", ()))
        if (0 in self.prefill_sets or 1 in self.prefill_sets
                or any(len(chains) != 1 for chains in self.prefill_sets.values())
                or any([layers_of(p) for p in chain[0]] != [layers_of(p) for p in self.parts]
                       for chain in self.prefill_sets.values())):
            for part in [*(p for chains in self.prefill_sets.values() for c in chains for p in c), *self.parts]:
                part.close()
            for sess in self._owned_sessions:
                sess.close()
            raise ValueError("Each prefill set needs one chunk size of at least 2, distinct from the others, "
                             "and the decode parts' layers.")
        self.prefill_sets = {size: chains[0] for size, chains in sorted(self.prefill_sets.items(), reverse=True)}
        self.prefill_parts = [part for chain in self.prefill_sets.values() for part in chain]
        self.prefill_tokens = max(self.prefill_sets, default=0)
        # Wire zero-copy chained runs for consecutive parts sharing a cDSP session.
        self._decode_runs = _wire_session_chains(self.parts)
        self._prefill_runs = {size: _wire_session_chains(chain) for size, chain in self.prefill_sets.items()}
        # Single-session pipeline owns the DSP: set KEEP_VTCM (bit 1) to avoid ~120 us/tok VTCM acquire+release.
        self._keep_vtcm_flag = 2 if len(self._decode_runs) == 1 else 0
        # A prompt's last piece runs padded in a larger chunk only when every
        # prefill program honors the valid-rows launch flag.
        self.prefill_padding = bool(self.prefill_sets) and all(
            "valid-rows/v1" in part.manifest["codegen"].get("hexagon_launch_flags", ()) for part in self.prefill_parts)
        # Prefill sets whose last part ends in logits (last_logits): a prompt's
        # last chunk gives its next-token logits, so every token runs in chunks.
        self.prefill_logits = bool(self.prefill_sets) and all(
            len(chain[-1].results) >= 2 for chain in self.prefill_sets.values())
        if self.parts[0].first_name != "input_ids" or any(p.first_name != "hidden" for p in self.parts[1:]):
            raise ValueError("A Hexagon pipeline starts at input_ids and continues with hidden states.")
        self.vocab_size = int(self.parts[-1].metadata["vocab_size"])
        layers = [index for part in self.parts for index in part.metadata.get("imported_layer_indices", ())]
        if layers != sorted(set(layers)):
            raise ValueError("Pipelined parts must cover distinct layers in order.")
        # The serving checks compare this with the checkpoint's layer count.
        self.model = SimpleNamespace(state_config=SimpleNamespace(num_layers=len(layers)))
        self.history = []
        self.capacity = min(part.capacity for part in self.parts if part.capacity is not None)
        self.sampling = sampling
        self.generator = torch.Generator().manual_seed(sampling.seed)
        self.length, self.closed, self._has_logits = 0, False, False
        self.logits = self.token = None
        self.load_ms = (time.perf_counter() - started) * 1000
        self.recomputed_tokens = 0
        # The first launch of each library rearranges its weights for the DSP
        # kernels (once per load): run it here, not in the first request.
        started = time.perf_counter()
        self.append(0)
        self.reset()
        started_chunk = time.perf_counter()
        self.append(0)  # timed after the first launch (its weight layout)
        self.decode_cost = time.perf_counter() - started_chunk
        # Every launch from an empty prefix: within the context, and the costs comparable.
        for size in self.prefill_sets:
            self.reset()
            self._prefill_chunk([0] * size)
        # The cost (seconds) of a chunk of each size, for planning padded prompts: timed on its
        # second launch (a program's first launch also lays out weights and checks offsets).
        self.prefill_cost = {}
        for size in self.prefill_sets:
            self.reset()
            started_chunk = time.perf_counter()
            self._prefill_chunk([0] * size)
            self.prefill_cost[size] = time.perf_counter() - started_chunk
        self.reset()
        self.prepare_ms = (time.perf_counter() - started) * 1000
        self.prefill_chunks = 0

    @classmethod
    def load(cls, parts, **kwargs):
        for key in ("device", "cuda_graph", "warmups"):  # GPU options of the artifact backend
            kwargs.pop(key, None)
        return cls(parts, **kwargs)

    def append(self, token):
        import torch
        self._require_open()
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length >= self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        value = torch.tensor([token], dtype=torch.int32)
        value, rest = _run_pipeline_chain(self._decode_runs, value, self._keep_vtcm_flag)
        self.logits, self.token = value, rest[0]
        self.length += 1
        self.history.append(token)
        self._has_logits = True

    def sample(self):
        self._require_open()
        if not self._has_logits:
            raise ValueError("Sampling requires logits from the current prefix")
        if self.sampling.temperature != 0:
            return int(sample_logits(self.logits.reshape(1, -1), self.sampling, generator=self.generator).item())
        return int(self.token.reshape(-1)[0])

    def rewind(self, length):
        self._require_open()
        if not 0 <= length <= self.length:
            raise ValueError("Rewind length is outside the current prefix")
        if length == self.length:
            return
        # The GDN recurrent state cannot be rewound: recompute the prefix.
        prefix = self.history[:length]
        self.reset()
        for token in prefix:
            self.append(token)
        self.recomputed_tokens += len(prefix)

    def _prefill_chunk(self, tokens, head=True, size=None):
        """``size``: the chunk program's rows, when larger than ``tokens`` (the rest padded)."""
        import torch
        size = len(tokens) if size is None else size
        valid = len(tokens)
        # Padding repeats the last token (any vocabulary ID: the padded rows change no state).
        value = torch.tensor(list(tokens) + [tokens[-1]] * (size - valid), dtype=torch.int32)
        # Without head: the chunk's next-token logits are not read (a later chunk or token follows).
        value, rest = _run_pipeline_chain(
            self._prefill_runs[size], value, (0 if head else 1) | self._keep_vtcm_flag,
            valid=valid if valid < size else None)
        if self.prefill_logits:
            self.logits, self.token = value, rest[0]

    def prefill(self, tokens):
        """Run a whole prompt from the empty prefix (the engine's batched prefill)."""
        self._require_open()
        tokens = [int(token) for token in tokens]
        if self.length:
            self.reset()
        if any(not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if len(tokens) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        # The plan is FlagMega's runtime policy (runtime/native, fmr_plan_prefill: the one implementation, which the
        # ggml-flagos provider runs too): with padded chunks that end in logits, of the exact plan (the largest chunks
        # that fit, the rest on the decode parts) and whole chunks of one size then the rest in the smallest chunk
        # that holds it (its rows after the prompt padded) or one decode step, the plan of the least measured cost
        # (prefill_cost, decode_cost), then the fewest calls, the fewest rows, the largest chunks. Otherwise the
        # exact plan, the last token on the decode parts unless the chunks end in logits.
        from flagmega.runtime.native_rt import plan_prefill
        sizes = list(self.prefill_sets)
        cost = getattr(self, "prefill_cost", None) or {}
        plan = plan_prefill(len(tokens), self.capacity, [(size, cost.get(size, 0.0)) for size in sizes],
                            getattr(self, "decode_cost", 0.0), measured=len(cost) == len(sizes),
                            padding=bool(self.prefill_padding), logits=bool(self.prefill_logits))
        done = 0
        for size, valid in plan:
            if size is None:
                break  # decode steps (appended below) end a plan
            self._prefill_chunk(tokens[done:done + valid], head=done + valid >= len(tokens),
                                size=size if valid < size else None)
            done += valid
            self.prefill_chunks += 1
        self.length, self.history = done, tokens[:done]
        self._has_logits = bool(done) and self.prefill_logits
        for token in tokens[done:]:
            self.append(token)

    def reset(self):
        self._require_open()
        for part in self.parts:
            part.reset()
        self.length, self._has_logits, self.history = 0, False, []

    def synchronize(self):
        return None

    def info(self):
        import torch
        self._require_open()
        unique_sessions = len({id(p.session) for p in self.parts})
        return {"backend": "flagmega", "device": "hexagon-v73",
                "prefill": (f"chunks of {', '.join(map(str, self.prefill_sets))}" if self.prefill_sets
                            else "compiled_token_scan"),
                "vllm": False, "prefill_chunks": self.prefill_chunks,
                "gpu": f"Hexagon cDSP, {unique_sessions} FastRPC sessions ({len(self.parts)} parts)",
                "recomputed_tokens": self.recomputed_tokens,
                "sessions": unique_sessions, "capacity": self.capacity, "vocab_size": self.vocab_size,
                "parts": [{"artifact": str(p.artifact), "part": p.metadata.get("model_part", "full"),
                           "layers": list(p.metadata.get("imported_layer_indices", ())),
                           "rdata_bytes": p.manifest["rdata"]["nbytes"], "last_dsp_us": p.dsp_us,
                           "last_host_us": p.host_us} for p in self.parts],
                "numerics_profile": self.parts[0].metadata.get("numerics_profile"),
                "load_ms": self.load_ms, "torch": torch.__version__}

    def _require_open(self):
        if self.closed:
            raise ValueError("Generation backend is closed")

    def close(self):
        if not self.closed:
            for part in [*self.prefill_parts, *self.parts]:  # importers before owners
                part.close()
            for sess in getattr(self, "_owned_sessions", ()):
                sess.close()
            self.closed = True


__all__ = ["HexagonPart", "HexagonPipelineBackend"]
