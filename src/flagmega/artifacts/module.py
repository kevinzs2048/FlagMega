# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable FlagMega compiler artifact with a strict section/ABI manifest."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.artifacts.host_staging import (
    HOST_STAGING_SOURCE_KIND, pack_host_staging, verify_host_staging, verify_host_staging_abi,
)
from flagmega.artifacts.manifest import (
    ARTIFACT_SCHEMA,
    module_abi,
    parse_sections,
    record_section,
    require_sections,
    resolve_artifact_path,
    section_map,
    verify_sections,
    write_json_atomic,
)
from flagmega.artifacts.rdata import RDATA_COMPOSITE_DIGEST_KINDS, pack_rdata, verify_rdata
from flagmega.artifacts.source_layout import SOURCE_LAYOUT_DIGEST, strict_json_loads
from flagmega.artifacts.program_sources import (
    PROGRAM_SOURCE_KIND, program_source_records, program_source_section_name,
)
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.programs.diagnostics import dump_schedules
from flagmega.errors import ArtifactError, IRSchemaError
from flagmega.ir import (
    IRModule,
    KernelDefinition,
    companion_suffix,
    emit_module,
    load_module,
    text_source,
    verify_module,
)
from flagmega.ir.model import _to_data

if TYPE_CHECKING:
    from flagmega.diagnostics import Dumper
    from flagmega.importer.checkpoint import Checkpoint


ARTIFACT_VERSION = 2

# Codegen backends an executable artifact can be emitted through. Both consume
# the same selected, bufferized TIR; they differ only in what they emit and how
# the runtime launches it.
CODEGEN_BACKENDS = ("triton", "cpp")

# Section kind per backend, so a manifest states which one produced it and
# `load_artifact` can require the right sections.
_CODEGEN_SECTION_KINDS = {
    "triton": "codegen.triton-python/v1",
    "cpp": "codegen.cpp-source/v1",
}


def _image_kind(digest_kind):
    if digest_kind == SOURCE_LAYOUT_DIGEST:
        return "rdata.image/v3"
    return "rdata.image/v2" if digest_kind in RDATA_COMPOSITE_DIGEST_KINDS else "rdata.image/v1"


def write_artifact(
    module: IRModule,
    output_dir: str | Path,
    *,
    target: str,
    checkpoint: Checkpoint | None = None,
    emit_executable: bool = False,
    codegen_backend: str = "triton",
    cpp_max_registers: int | None = None,
    cpp_operator_profile: str | None = None,
    cpp_build_library: bool = True,
    triton_trace=None,
    readonly_layout_policy=None,
    dumper: Dumper | None = None,
    rdata_cache_dir: str | Path | None = None,
    readonly_source=None,
    require_reflink: bool = False,
    expert_bank_manifest: str | Path | None = None,
    expert_bank_grid: str | Path | None = None,
    expert_bank_pins: Mapping[str, object] | None = None,
) -> Path:
    """Write an artifact, optionally requiring payload clones to share extents.

    The explicit policy crosses the asset worker boundary. It does not prohibit
    ordinary checkpoint materialization or copying small metadata files.

    ``cpp_build_library=False`` writes a C++ artifact without its library, for a
    caller that links the sources of several artifacts into one. The runtime
    cannot launch such an artifact by itself.
    """
    if not cpp_build_library and (codegen_backend != "cpp" or not emit_executable):
        raise ArtifactError("cpp_build_library=False requires an executable C++ artifact.")
    if type(require_reflink) is not bool:
        raise TypeError("require_reflink must be a bool")
    from flagmega.codegen.cpp.build import validate_cpp_max_registers
    validate_cpp_max_registers(
        cpp_max_registers, target=target, codegen_backend=codegen_backend,
        emit_executable=emit_executable)
    if cpp_operator_profile is not None:
        from flagmega.codegen.cpp.operator_profile import validate_option
        validate_option(cpp_operator_profile, target=target, codegen_backend=codegen_backend,
                        emit_executable=emit_executable)
    if triton_trace is not None:
        from flagmega.codegen.triton.programs.trace_config import validate_option
        validate_option(triton_trace, target=target, codegen_backend=codegen_backend,
                        emit_executable=emit_executable)
    if readonly_layout_policy is not None:
        from flagmega.codegen.readonly_layout_policy import validate_option
        validate_option(readonly_layout_policy, target=target, codegen_backend=codegen_backend,
                        emit_executable=emit_executable)
    verify_module(module)
    if codegen_backend not in CODEGEN_BACKENDS:
        raise ArtifactError(
            f"Unknown codegen backend {codegen_backend!r}; "
            f"expected one of {list(CODEGEN_BACKENDS)}."
        )
    plan = None
    if module.stage == "bufferized_tir":
        from flagmega.ir import verify_buffer_plan

        plan = verify_buffer_plan(module)
    if checkpoint is not None and module.stage != "bufferized_tir":
        raise ArtifactError("Readonly data can only be packed from bufferized_tir.")
    if emit_executable and plan is not None and plan.rdata_bytes and checkpoint is None:
        raise ArtifactError(
            "Executable artifacts with readonly-data buffers require a checkpoint to materialize rdata; "
            "pass --checkpoint when compiling or resuming edited Python IR.")
    if (emit_executable and checkpoint is None and
            (module.metadata.get("host_staging_tables") is not None or module.metadata.get("ple_layer_ids")
             or module.metadata.get("host_token_embedding"))):
        raise ArtifactError("Executable artifacts with host staging require a checkpoint to snapshot lookup tables.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=expert_bank_pins is None)
    bank = None if plan is None else plan.expert_bank
    bank_descriptor, bank_sections = None, []
    if bank is not None and emit_executable:
        if codegen_backend != "triton" or target != "nvidia-sm120":
            raise ArtifactError("Expert bank execution requires the SM120 Triton runtime.")
        if bank.nvfp4 is not None:
            if checkpoint is None or any(value is not None for value in
                                         (expert_bank_manifest, expert_bank_grid, expert_bank_pins)):
                raise ArtifactError("ModelOpt expert bank requires its safetensors checkpoint.")
            from flagmega.artifacts.source_layout import pack_modelopt_expert_bank

            bank_descriptor, bank_sections = pack_modelopt_expert_bank(
                destination, bank, checkpoint, module.metadata["model_prefix"])
        else:
            from flagmega.artifacts.source_layout import snapshot_expert_bank

            bank_descriptor, bank_sections = snapshot_expert_bank(
                destination, bank, expert_bank_manifest, expert_bank_grid, require_reflink=require_reflink,
                pins=expert_bank_pins)
    elif expert_bank_manifest is not None or expert_bank_grid is not None or expert_bank_pins is not None:
        raise ArtifactError("Expert bank assets require an executable with a typed expert bank plan.")
    host_staging, host_staging_sections = (
        pack_host_staging(module, checkpoint, destination, require_reflink=require_reflink)
        if emit_executable and checkpoint is not None else (None, [])
    )
    ir_dir = destination / "ir"
    ir_dir.mkdir(exist_ok=True)
    # IR and source emission read immutable compiler objects; packing writes
    # disjoint asset files and spends its time in NumPy, hashing and I/O. Start
    # both producers together rather than putting serialization on the weight
    # materialization critical path. Publish the manifest only after both join.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="flagmega-assets") as worker:
        rdata_future = (
            worker.submit(pack_rdata, module, checkpoint, destination / "assets",
                          cache_dir=rdata_cache_dir, readonly_source=readonly_source,
                          require_reflink=require_reflink)
            if checkpoint is not None else None
        )
        final_ir = emit_module(module, ir_dir / "final.py")
        codegen = (
            _render_codegen_package(module, destination, target=target, codegen_backend=codegen_backend,
                                    cpp_max_registers=cpp_max_registers, cpp_operator_profile=cpp_operator_profile,
                                    cpp_build_library=cpp_build_library, triton_trace=triton_trace, readonly_layout_policy=readonly_layout_policy, dumper=dumper)
            if emit_executable else None
        )
        rdata = rdata_future.result() if rdata_future is not None else None
    if plan is not None and not emit_executable:
        dump_schedules(module, dumper)
    sections = [
        record_section(destination, final_ir, name="ir.python", kind="ir.python/v1"),
        record_section(
            destination,
            final_ir.with_suffix(companion_suffix(module)),
            name="ir.text",
            kind="ir.text/v1",
        ),
    ]
    if rdata is not None:
        sections.extend((
            record_section(
                destination,
                destination / "assets" / "rdata.index.json",
                name="rdata.index",
                kind="rdata.index/v1",
            ),
            record_section(
                destination,
                destination / "assets" / "rdata.bin",
                name="rdata.image",
                kind=_image_kind(rdata.get("digest_kind")),
                known_sha256=str(rdata["sha256"]),
                known_nbytes=int(rdata["nbytes"]),
            ),
        ))
        for index, source in enumerate(rdata.get("sources", [])):
            if "external" in source:
                continue  # referenced in place, not part of the artifact (verified against the index at load)
            sections.append(record_section(
                destination, destination / "assets" / source["path"],
                name=f"rdata.source.{index}", kind="rdata.source/v1",
                known_sha256=source["sha256"], known_nbytes=source["nbytes"],
            ))
    if codegen is not None:
        sections.append(record_section(
            destination,
            destination / str(codegen["source"]),
            name="codegen.source",
            kind=_CODEGEN_SECTION_KINDS[codegen_backend],
        ))
        for record in program_source_records(codegen):
            sections.append(record_section(
                destination, resolve_artifact_path(destination, record["source"]),
                name=program_source_section_name(record), kind=PROGRAM_SOURCE_KIND))
        if codegen.get("triton_readonly_layout") is not None:
            sections.append(record_section(
                destination, destination / codegen["triton_readonly_layout"]["file"],
                name="codegen.readonly_layout", kind="flagmega.triton-readonly-layout/v1"))
        if codegen.get("triton_trace") is not None:
            for field in ("config", "dictionary"):
                sections.append(record_section(
                    destination, destination / codegen["triton_trace"][field + "_file"],
                    name=f"diagnostic.trace.{field}", kind=f"diagnostic.trace-{field}/v1"))
        # A C++ package is only loadable through its built library, so the
        # library is a verified section too: a hand-edited or stale .so is
        # rejected at load time exactly as a stale generated source is.
        if codegen_backend == "cpp" and codegen["library"] is not None:
            sections.append(record_section(
                destination,
                destination / str(codegen["library"]),
                name="codegen.library",
                kind="codegen.cpp-library/v1",
            ))
    manifest = {
        "flagmega_artifact_version": ARTIFACT_VERSION,
        "schema": ARTIFACT_SCHEMA,
        "status": "executable" if codegen is not None else "compiler_ir",
        "target": target,
        "entry": module.entry,
        "dialect": module.dialect,
        "stage": module.stage,
        "semantic_hash": module.semantic_hash,
        "abi": module_abi(module),
        "sections": [section.to_data() for section in (*sections, *bank_sections, *host_staging_sections)],
        "final_ir": final_ir.relative_to(destination).as_posix(),
        "final_text": final_ir.with_suffix(companion_suffix(module)).relative_to(destination).as_posix(),
        "selections": [record.to_data() for record in module.selections],
        "metadata": _to_data(module.metadata),
        "rdata": None if rdata is None else {
            "index": "assets/rdata.index.json",
            "image": "assets/rdata.bin",
            "nbytes": rdata["nbytes"],
            "sha256": rdata["sha256"],
            "digest_kind": rdata.get("digest_kind", "sha256"),
        },
        **({"host_staging": host_staging} if host_staging is not None else {}),
        **({"expert_bank": bank_descriptor} if bank_descriptor is not None else {}),
        "codegen": codegen,
        # Stated even for a compiler_ir artifact: "which backend would emit
        # this" is a property of the compile, and the loader needs it before
        # it has looked at the codegen descriptor.
        "codegen_backend": codegen_backend,
    }
    write_json_atomic(destination / "artifact.json", manifest)
    return destination


def _render_codegen_package(
    module: IRModule,
    destination: Path,
    *,
    target: str,
    codegen_backend: str,
    cpp_max_registers: int | None = None,
    cpp_operator_profile: str | None = None,
    cpp_build_library: bool = True,
    triton_trace=None,
    readonly_layout_policy=None,
    dumper: Dumper | None,
) -> dict[str, object]:
    if codegen_backend == "triton":
        return render_triton_package(module, destination, dumper=dumper, triton_trace=triton_trace,
                                     readonly_layout_policy=readonly_layout_policy)
    from flagmega.codegen.cpp import render_cpp_package_artifact

    return render_cpp_package_artifact(
        module, destination, target=target, cpp_max_registers=cpp_max_registers, cpp_operator_profile=cpp_operator_profile, dumper=dumper,
        build_library=cpp_build_library,
    )


def refresh_artifact_codegen(
    path: str | Path, *, dumper: Dumper | None = None,
    kernel_rewrite: Callable[[IRModule], Sequence[KernelDefinition]] | None = None,
    target: str | None = None,
    input_ir: str | Path | None = None,
) -> Path:
    """Re-render kernels while retaining the artifact's closed readonly snapshot.

    Readonly bytes and their integrity descriptors are retained verbatim.
    Payload checking remains at the runtime mapping boundary, as for ordinary
    metadata loads. An optional rewrite may change kernel dispatch attributes
    and schedules; graph, constants, buffer signatures, effects and workspaces
    stay fixed. Such an edit publishes a new verified IR checkpoint as well.
    A replacement bufferized IR can change transient allocations and launch
    boundaries if it retains the verified readonly data contract.
    The caller owns publication to this directory; readers can keep using the
    old source while a new content-addressed source is staged and the manifest
    is replaced atomically.
    """
    artifact = Path(path).resolve()
    manifest_path = artifact / "artifact.json"
    before = manifest_path.read_bytes() if manifest_path.is_file() else None
    manifest, module = load_artifact(artifact, verify_rdata_payload=False)
    if (manifest.get("status") != "executable"
            or manifest.get("codegen_backend", "triton") != "triton"
            or manifest.get("flagmega_artifact_version") != ARTIFACT_VERSION):
        raise ArtifactError("Codegen refresh requires a current executable Triton artifact.")
    if target is not None and target != manifest["target"]:
        raise ArtifactError(f"Codegen refresh target {target!r} differs from the artifact target.")
    if manifest.get("codegen", {}).get("triton_trace") is not None:
        raise ArtifactError("Diagnostic trace artifacts require fresh emission with an explicit trace configuration.")
    if manifest.get("codegen", {}).get("triton_readonly_layout") is not None:
        raise ArtifactError("Readonly device-layout artifacts require fresh emission with an explicit policy.")
    original_hash = module.semantic_hash
    if input_ir is not None:
        if kernel_rewrite is not None:
            raise ArtifactError("Codegen refresh accepts either an IR checkpoint or a kernel rewrite.")
        replacement = load_module(input_ir, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
        _verify_refresh_readonly(artifact, manifest, module, replacement)
        module = replacement
    if kernel_rewrite is not None:
        try:
            definitions = tuple(kernel_rewrite(module))
            originals = {value.name: value for value in module.kernel_definitions}
            if (len(definitions) != len(originals) or {value.name for value in definitions} != set(originals)):
                raise ArtifactError("Kernel rewrite must preserve the complete kernel ABI.")
            for value in definitions:
                old = originals[value.name]
                expected = replace(old, dispatch=replace(old.dispatch, microkernel=value.dispatch.microkernel,
                                                         semantic_attrs=value.dispatch.semantic_attrs))
                if (value != expected
                        or value.dispatch.microkernel.shared_workspaces != old.dispatch.microkernel.shared_workspaces
                        or value.dispatch.microkernel.transfer_pipeline != old.dispatch.microkernel.transfer_pipeline):
                    raise ArtifactError("Kernel rewrite must preserve kernel signatures, effects and workspace ABI.")
            module = verify_module(replace(module, kernel_definitions=definitions))
        except IRSchemaError as error:
            raise ArtifactError(f"Kernel rewrite violates the verified kernel signature/ABI: {error}") from error
    with tempfile.TemporaryDirectory(prefix=".flagmega-codegen-", dir=artifact) as staging:
        staging = Path(staging)
        replacement_sections = {}
        if module.semantic_hash != original_hash:
            final_ir = emit_module(module, staging / f"final-{module.semantic_hash}.py")
            for file, name, kind in ((final_ir, "ir.python", "ir.python/v1"),
                                     (final_ir.with_suffix(companion_suffix(module)), "ir.text", "ir.text/v1")):
                destination = resolve_artifact_path(artifact, f"ir/{file.name}")
                os.replace(file, destination)
                replacement_sections[name] = record_section(artifact, destination, name=name, kind=kind).to_data()
            manifest = {**manifest, "semantic_hash": module.semantic_hash, "abi": module_abi(module),
                        "metadata": _to_data(module.metadata),
                        "selections": [record.to_data() for record in module.selections],
                        "final_ir": replacement_sections["ir.python"]["path"],
                        "final_text": replacement_sections["ir.text"]["path"]}
        codegen = render_triton_package(module, staging, dumper=dumper)
        source = resolve_artifact_path(staging, str(codegen["source"]))
        relative = f"codegen/{codegen['source_sha256']}.py"
        destination = resolve_artifact_path(artifact, relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)
        replacement_sections["codegen.source"] = record_section(
            artifact, destination, name="codegen.source", kind=_CODEGEN_SECTION_KINDS["triton"]).to_data()
        program_records = []
        for record in program_source_records(codegen):
            staged_source = resolve_artifact_path(staging, record["source"])
            program_relative = f"codegen/programs/{record['source_sha256']}/{record['symbol']}.py"
            program_destination = resolve_artifact_path(artifact, program_relative)
            program_destination.parent.mkdir(parents=True, exist_ok=True)
            if not program_destination.exists():
                os.replace(staged_source, program_destination)
            section = record_section(
                artifact, program_destination, name=program_source_section_name(record),
                kind=PROGRAM_SOURCE_KIND)
            if section.sha256 != record["source_sha256"]:
                raise ArtifactError("Existing program source differs from the rendered source identity.")
            replacement_sections[program_source_section_name(record)] = section.to_data()
            program_records.append({**record, "source": program_relative})
        codegen = {**codegen, "source": relative,
                   **({"program_sources": program_records} if program_records else {})}
        sections = [replacement_sections.get(value["name"], value) for value in manifest["sections"]
                    if not value["name"].startswith("codegen.program.")]
        sections.extend(value for name, value in replacement_sections.items()
                        if name.startswith("codegen.program."))
        if manifest_path.read_bytes() != before:
            raise ArtifactError("Artifact manifest changed during codegen refresh; refusing to overwrite it.")
        write_json_atomic(manifest_path, {**manifest, "codegen": codegen, "sections": sections})
    return artifact


def _verify_refresh_readonly(artifact, manifest, original, replacement):
    if (original.entry != replacement.entry
            or original.metadata.get("target") != replacement.metadata.get("target")
            or {output: recipe.fingerprint for recipe in original.constant_recipes for output in recipe.outputs}
            != {output: recipe.fingerprint for recipe in replacement.constant_recipes for output in recipe.outputs}):
        raise ArtifactError("Replacement IR differs in entry, target or readonly recipes.")
    for key in ("expert_bank", "host_staging_tables", "host_token_embedding", "ple_layer_ids",
                "checkpoint_path", "revision", "model_prefix"):
        if original.metadata.get(key) != replacement.metadata.get(key):
            raise ArtifactError(f"Replacement IR differs in readonly metadata {key!r}.")
    if manifest.get("host_staging") is not None:
        verify_host_staging_abi(replacement, manifest["host_staging"])
    if manifest.get("rdata") is not None:
        root = resolve_artifact_path(artifact, manifest["rdata"]["index"]).parent
        verify_rdata(root, module=replacement, verify_image_bytes=False)


def load_artifact(
    path: str | Path,
    *,
    verify_rdata_payload: bool = True,
    expert_bank_pins: Mapping[str, object] | None = None,
) -> tuple[dict[str, object], IRModule]:
    """Load and verify an artifact's manifest, sections and IR.

    ``verify_rdata_payload=False`` defers rdata, expert image, and host staging
    payload digests to the runtime. Expert tables and every metadata and
    contract check still run. Leave it enabled for artifact audits.
    """

    artifact = Path(path).resolve()
    manifest_path = artifact / "artifact.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"FlagMega artifact manifest is missing: {manifest_path}.")
    try:
        manifest = strict_json_loads(manifest_path.read_bytes())
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Cannot read FlagMega artifact manifest {manifest_path}: {error}.") from error
    if not isinstance(manifest, dict):
        raise ArtifactError("FlagMega artifact manifest must be a JSON object.")
    version = manifest.get("flagmega_artifact_version")
    if version == 1:
        if expert_bank_pins is not None:
            raise ArtifactError("Expert bank run pins require a typed expert bank artifact.")
        if "host_staging" in manifest:
            raise ArtifactError("Host staging source sections require a v2 artifact.")
        return _load_legacy_v1(
            artifact, manifest, verify_rdata_payload=verify_rdata_payload
        )
    if version != ARTIFACT_VERSION or manifest.get("schema") != ARTIFACT_SCHEMA:
        raise ArtifactError(
            f"Unsupported FlagMega artifact version/schema {version!r}/{manifest.get('schema')!r}.")
    sections = parse_sections(manifest.get("sections"))
    rdata_descriptor = manifest.get("rdata")
    deferred_hashes = (
        frozenset({"rdata.image", *(section.name for section in sections if section.kind == "rdata.source/v1")})
        if rdata_descriptor is not None
        else frozenset()
    )
    bank_section_names = {section.name for section in sections if section.name.startswith("expert_bank.")}
    host_section_names = {section.name for section in sections if section.kind == HOST_STAGING_SOURCE_KIND}
    verify_sections(artifact, sections, defer_hashes=deferred_hashes | bank_section_names | host_section_names)
    by_name = section_map(sections)
    host_staging = manifest.get("host_staging")
    if "host_staging" in manifest and (host_staging is None or manifest.get("status") != "executable"):
        raise ArtifactError("Host staging requires a descriptor on an executable artifact.")
    verify_host_staging(artifact, host_staging, by_name, verify_payload=verify_rdata_payload)
    required = {"ir.python": "ir.python/v1", "ir.text": "ir.text/v1"}
    if rdata_descriptor is not None:
        if not isinstance(rdata_descriptor, Mapping):
            raise ArtifactError("Artifact rdata descriptor must be an object or null.")
        image_kind = _image_kind(rdata_descriptor.get("digest_kind"))
        required.update({"rdata.index": "rdata.index/v1", "rdata.image": image_kind})
    # Older v2 artifacts predate the backend field; they are all Triton.
    codegen_backend = str(manifest.get("codegen_backend", "triton"))
    if codegen_backend not in CODEGEN_BACKENDS:
        raise ArtifactError(
            f"Artifact declares unknown codegen backend {codegen_backend!r}."
        )
    status = manifest.get("status")
    if not isinstance(status, str) or status not in {"executable", "compiler_ir"}:
        raise ArtifactError(f"Unsupported artifact status {status!r}.")
    if status == "executable":
        required["codegen.source"] = _CODEGEN_SECTION_KINDS[codegen_backend]
        if codegen_backend == "cpp" and (manifest.get("codegen") or {}).get("library") is not None:
            required["codegen.library"] = "codegen.cpp-library/v1"
    require_sections(by_name, required)
    if str(manifest.get("final_ir")).replace("\\", "/") != by_name["ir.python"].path:
        raise ArtifactError("Artifact final_ir does not identify the ir.python section.")
    if str(manifest.get("final_text")).replace("\\", "/") != by_name["ir.text"].path:
        raise ArtifactError("Artifact final_text does not identify the ir.text section.")
    module = _load_ir(resolve_artifact_path(artifact, by_name["ir.python"].path))
    _verify_manifest_module_contract(manifest, module)
    if host_staging is not None:
        verify_host_staging_abi(module, host_staging)
    bank_descriptor = manifest.get("expert_bank")
    bank_request = module.metadata.get("expert_bank")
    if bank_request is not None and manifest["status"] == "executable":
        from flagmega.artifacts.source_layout import verify_expert_bank_assets
        from flagmega.ir import verify_buffer_plan

        if module.stage != "bufferized_tir" or codegen_backend != "triton" or manifest.get("target") != "nvidia-sm120":
            raise ArtifactError("Expert bank execution requires bufferized SM120 Triton.")
        bank = verify_buffer_plan(module).expert_bank
        verify_expert_bank_assets(artifact, bank_descriptor, bank, by_name, verify_images=verify_rdata_payload,
                                  pins=expert_bank_pins)
    elif bank_descriptor is not None or bank_section_names or expert_bank_pins is not None:
        raise ArtifactError("Artifact has expert bank assets without an executable expert bank binding.")
    final_text = resolve_artifact_path(artifact, by_name["ir.text"].path)
    if final_text.read_text(encoding="utf-8") != text_source(module):
        raise ArtifactError("FlagMega artifact compact IL/script dump is stale.")
    rdata = rdata_descriptor
    if rdata is not None:
        if not isinstance(rdata, Mapping):
            raise ArtifactError("Artifact rdata descriptor must be an object or null.")
        if str(rdata.get("index")) != by_name["rdata.index"].path:
            raise ArtifactError("Artifact rdata index path does not match its section.")
        if str(rdata.get("image")) != by_name["rdata.image"].path:
            raise ArtifactError("Artifact rdata image path does not match its section.")
        # The payload digest is deferred to the component that maps the bytes, the
        # same delegation ``defer_hashes`` already applies to the image section.
        # Loading inspects metadata; it never reads the payload, and for a
        # chip-sharded image it cannot know which segment this rank will map.
        # Hashing here would cost a full pass over the image that the runtime
        # then repeats, scoped correctly, moments later.
        index = verify_rdata(
            resolve_artifact_path(artifact, by_name["rdata.index"].path).parent,
            module=module,
            verify_image_bytes=verify_rdata_payload,
        )
        if index["sha256"] != rdata.get("sha256") or index["nbytes"] != rdata.get("nbytes"):
            raise ArtifactError("FlagMega artifact rdata summary does not match its verified index.")
        if index.get("digest_kind", "sha256") != rdata.get("digest_kind", "sha256"):
            raise ArtifactError("FlagMega artifact rdata digest kind does not match its verified index.")
        image_section = by_name["rdata.image"]
        expected_kind = _image_kind(index.get("digest_kind"))
        if image_section.kind != expected_kind:
            raise ArtifactError("FlagMega artifact rdata image section digest kind does not match its index.")
        if index["sha256"] != image_section.sha256 or index["nbytes"] != image_section.nbytes:
            raise ArtifactError("FlagMega artifact rdata image section does not match its verified index.")
        source_sections = {name: section for name, section in by_name.items() if section.kind == "rdata.source/v1"}
        expected_sources = {f"rdata.source.{i}": source for i, source in enumerate(index.get("sources", []))
                            if "external" not in source}
        if set(source_sections) != set(expected_sources):
            raise ArtifactError("FlagMega artifact source sections do not cover its rdata snapshots.")
        for name, source in expected_sources.items():
            section = source_sections[name]
            if (section.path != f"assets/{source['path']}" or section.nbytes != source["nbytes"]
                    or section.sha256 != source["sha256"]):
                raise ArtifactError("FlagMega artifact source section differs from its rdata index.")
    codegen = manifest.get("codegen")
    if manifest.get("status") == "executable":
        if not isinstance(codegen, Mapping):
            raise ArtifactError("Executable artifact must contain a codegen descriptor.")
        source = by_name["codegen.source"]
        if str(codegen.get("source")) != source.path or codegen.get("source_sha256") != source.sha256:
            raise ArtifactError("Artifact codegen descriptor does not match its source section.")
        if not str(codegen.get("kind", "")) or not str(codegen.get("symbol", "")):
            raise ArtifactError("Artifact codegen descriptor requires non-empty kind and symbol.")
        if codegen.get("triton_readonly_layout") is not None or "codegen.readonly_layout" in by_name:
            from flagmega.codegen.triton.layout.nvidia_readonly_layout import validate_layout_section
            validate_layout_section(artifact, codegen, by_name, module.semantic_hash)
        records = program_source_records(codegen)
        expected_programs = {program_source_section_name(record): record for record in records}
        actual_programs = {name: section for name, section in by_name.items()
                           if name.startswith("codegen.program.") or section.kind == PROGRAM_SOURCE_KIND}
        if set(actual_programs) != set(expected_programs):
            raise ArtifactError("Artifact program source sections do not match its declared source files.")
        if codegen_backend != "triton" and records:
            raise ArtifactError("Program source layout requires the Triton codegen backend.")
        for name, record in expected_programs.items():
            section = actual_programs[name]
            if (section.kind != PROGRAM_SOURCE_KIND or section.path != record["source"]
                    or section.sha256 != record["source_sha256"]):
                raise ArtifactError("Artifact program source descriptor does not match its source section.")
        if any("q8_schedule" in scope for scope in (manifest.get("metadata", {}), module.metadata, codegen)):
            from flagmega.codegen.triton.programs.kernel_programs import verify_q8_schedule_export

            verify_q8_schedule_export(
                manifest, module, records,
                read_source=lambda path: resolve_artifact_path(artifact, path).read_bytes(),
            )
        if codegen_backend == "cpp" and codegen.get("library") is None:
            if "codegen.library" in by_name or codegen.get("library_sha256") is not None:
                raise ArtifactError("Source-only C++ artifact must not carry a library section.")
        elif codegen_backend == "cpp":
            library = by_name["codegen.library"]
            if (
                str(codegen.get("library")) != library.path
                or codegen.get("library_sha256") != library.sha256
            ):
                raise ArtifactError(
                    "Artifact codegen descriptor does not match its built "
                    "library section."
                )
    elif codegen is not None:
        raise ArtifactError("compiler_ir artifact cannot contain a codegen descriptor.")
    return manifest, module


def _load_ir(path: Path) -> IRModule:
    try:
        return load_module(path)
    except ArtifactError:
        raise
    except Exception as error:
        raise ArtifactError(f"Cannot load artifact IR {path}: {error}.") from error


def _verify_manifest_module_contract(manifest: Mapping[str, object], module: IRModule) -> None:
    if module.semantic_hash != manifest.get("semantic_hash"):
        raise ArtifactError("FlagMega artifact semantic hash does not match final IR.")
    for field, actual in (
        ("entry", module.entry),
        ("dialect", module.dialect),
        ("stage", module.stage),
    ):
        if manifest.get(field) != actual:
            raise ArtifactError(f"Artifact {field} does not match final IR.")
    target = manifest.get("target")
    if not isinstance(target, str) or not target:
        raise ArtifactError("Artifact target must be a non-empty string.")
    if manifest.get("abi") != module_abi(module):
        raise ArtifactError("Artifact runtime ABI does not match final IR functions and types.")


def _load_legacy_v1(
    artifact: Path,
    manifest: dict[str, object],
    *,
    verify_rdata_payload: bool = True,
) -> tuple[dict[str, object], IRModule]:
    """Read existing v1 build artifacts without weakening the v2 writer contract."""

    final_ir = resolve_artifact_path(artifact, str(manifest.get("final_ir", "")))
    module = _load_ir(final_ir)
    if module.semantic_hash != manifest.get("semantic_hash"):
        raise ArtifactError("FlagMega artifact semantic hash does not match final IR.")
    final_text = resolve_artifact_path(artifact, str(manifest.get("final_text", "")))
    if not final_text.is_file() or final_text.read_text(encoding="utf-8") != text_source(module):
        raise ArtifactError("FlagMega artifact compact IL/script dump is missing or stale.")
    rdata = manifest.get("rdata")
    if rdata is not None:
        if not isinstance(rdata, Mapping):
            raise ArtifactError("Legacy artifact rdata descriptor must be an object.")
        index_path = resolve_artifact_path(artifact, str(rdata.get("index", "")))
        index = verify_rdata(
            index_path.parent, module=module, verify_image_bytes=verify_rdata_payload
        )
        if index["sha256"] != rdata.get("sha256") or index["nbytes"] != rdata.get("nbytes"):
            raise ArtifactError("FlagMega artifact rdata summary does not match its verified index.")
    codegen = manifest.get("codegen")
    if codegen is not None:
        if not isinstance(codegen, Mapping):
            raise ArtifactError("Legacy artifact codegen descriptor must be an object.")
        source = resolve_artifact_path(artifact, str(codegen.get("source", "")))
        if not source.is_file():
            raise ArtifactError("Legacy artifact generated source is missing.")
        import hashlib

        if hashlib.sha256(source.read_bytes()).hexdigest() != codegen.get("source_sha256"):
            raise ArtifactError("Legacy artifact generated source does not match its hash.")
        for record in program_source_records(codegen):
            program_source = resolve_artifact_path(artifact, record["source"])
            if (not program_source.is_file()
                    or hashlib.sha256(program_source.read_bytes()).hexdigest() != record["source_sha256"]):
                raise ArtifactError("Legacy artifact program source does not match its hash.")
    return manifest, module
