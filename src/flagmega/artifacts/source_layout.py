# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Source snapshots and byte-address programs for readonly tensor views.

No numeric operation is deferred. A program composes contiguous checkpoint
bytes, a concat and representation-preserving views with the existing dense
chip/block ABI. The device loader fuses this address map with host-to-device
transfer, avoiding both compiler-side reordering and an intermediate image.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Mapping

from flagmega.artifacts.manifest import hash_file, record_section, resolve_artifact_path
from flagmega.artifacts.source_verification import (
    file_identity,
    remember_snapshot_digest,
    verified_source_digest,
)
from flagmega.errors import ArtifactError, IRVerificationError
from flagmega.ir import DistributedBufferStorageKind, VectorType
from flagmega.ir.bufferization.memory_pool import (
    EXPERT_BANK_SCHEMA, I64_MAX, IQ3S_GRID_SHA256, NVFP4_PACK_SCHEMA, ExpertBank, NVFP4ExpertLayout,
)
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.distributed_type import BlockCyclicSplit, block_owner_axes, chip_owner_axes
from flagmega.ir.local_shard import local_shard_descriptor, unravel_placement_index
from flagmega.ir.op_fusion import has_ops
from flagmega.ir.ops.core import get_definition, tensor_nbytes

SOURCE_LAYOUT_SCHEMA = "flagmega.rdata-index/v5"
SOURCE_LAYOUT_DIGEST = "sha256-source-layout/v1"

EXPERT_PACK_SCHEMA = "flagmega.r000-expert-bank/v1"
RANKED_EXPERT_PACK_SCHEMA = "flagmega.r000-expert-bank/v2"
ROUTE_PROFILE_SCHEMA = "flagmega.r004.route-profile/v1"
PLACEMENT_RULE = "per_layer_frequency_swaps"
PLACEMENT_RESIDENT_COUNT = 206
ROUTE_PROFILE_HASH_KEYS = (
    "gguf_sha256", "corpus_manifest_sha256", "settings_sha256", "token_stream_manifest_sha256",
    "route_observations_sha256", "counts_sha256",
)
EXPERT_BANK_FILES = {
    "resident_base": "resident.bin",
    "cold_mapped_base": "cold.bin",
    "layer_desc": "layer_desc.bin",
    "expert_offsets": "expert_offsets.bin",
    "iq3s_grid": "iq3s_grid.bin",
}
EXPERT_IMAGE_ROOTS = ("resident_base", "cold_mapped_base")
_RANKED_FILE_LAYOUT = {
    "resident.bin": (12_246_564_864, None),
    "cold.bin": (2_972_467_200, None),
    "layer_desc.bin": (5_760, [40, 18]),
    "expert_offsets.bin": (163_840, [40, 256, 2]),
}
_RANKED_PACK_FIELDS = frozenset({
    "schema", "source", "model", "placement", "component_order", "expert_image_transform",
    "image_order", "alignment_bytes", "stage", "files", "layer_desc_fields", "component_fields",
    "expert_offsets_fields", "tier_begins_relative_to", "expert_offsets_relative_to",
    "layers", "proofs", "identity", "placement_binding_sha256",
})


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def json_sha256(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def strict_json_loads(raw):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}.")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value!r}.")

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def select_ranked_experts(counts):
    """Reproduce the selection and the physical swap schedule from dense counts."""
    if not isinstance(counts, list) or len(counts) != 40:
        raise ValueError("Route counts must have 40 dense rows.")
    resident = PLACEMENT_RESIDENT_COUNT
    prefix = set(range(resident))
    ordered, swaps = [], []
    for layer, row in enumerate(counts):
        if not isinstance(row, list) or len(row) != 256 or any(type(n) is not int or n < 0 for n in row):
            raise ValueError(f"Layer {layer} requires 256 nonnegative integer counts.")
        rank = sorted(range(256), key=lambda expert: (-row[expert], expert >= resident, expert))[:resident]
        selected = set(rank)
        ordered.append(rank)
        swaps.append([[p, d] for p, d in zip(sorted(selected - prefix), sorted(prefix - selected), strict=True)])
    return dict(version=1, rule=PLACEMENT_RULE, resident_count=resident, cold_count=256 - resident,
                ordered_resident_ids=ordered, swap_pairs=swaps)


def expert_pack_identity(manifest):
    source = manifest["source"]
    return json_sha256(dict(schema=manifest["schema"], source_path=source["path"], source_sha256=source["sha256"],
                            placement=manifest["placement"], alignment_bytes=manifest["alignment_bytes"]))


def placement_binding_sha256(manifest):
    source = manifest["source"]
    return json_sha256(dict(domain="flagmega.expert-bank.placement-binding/v1", schema=manifest["schema"],
                            source=dict(bytes=source["bytes"], sha256=source["sha256"]),
                            image_order=manifest["image_order"], alignment_bytes=manifest["alignment_bytes"],
                            placement=manifest["placement"], files=manifest["files"]))


def expert_pack_pins(manifest, manifest_sha256):
    """Fields independently pinned in a ranked run receipt before export."""
    return dict(schema=manifest["schema"], source={key: manifest["source"][key] for key in ("bytes", "sha256")},
                profile_sha256=manifest["placement"]["profile_sha256"],
                selection_sha256=manifest["placement"]["selection_sha256"],
                placement_binding_sha256=manifest["placement_binding_sha256"],
                manifest_sha256=manifest_sha256, files=manifest["files"])


def verify_expert_pack_pins(manifest, manifest_sha256, pins):
    if manifest["schema"] != RANKED_EXPERT_PACK_SCHEMA:
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked run pins require an explicit placement.")
    expected = expert_pack_pins(manifest, manifest_sha256)
    if not isinstance(pins, Mapping) or any(key not in pins for key in expected) or canonical_json(
            {key: pins[key] for key in expected}) != canonical_json(expected):
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked expert bank differs from the independent run pins.")
    # These pins can be supplied explicitly as well as through the aggregate
    # binding digest. Older ranked run receipts supply only that digest.
    placement = manifest["placement"]
    for key in ("counts_sha256", "prefix"):
        if key in pins and canonical_json(pins[key]) != canonical_json(placement[key]):
            raise ArtifactError(f"C3_PLACEMENT_BINDING: ranked expert bank differs from the independent {key} pin.")


def _validate_ranked_files(files):
    if not isinstance(files, dict) or files.keys() != _RANKED_FILE_LAYOUT.keys():
        raise ArtifactError("C3_PLACEMENT_BINDING: expected exactly two images and two tables.")
    for name, (nbytes, shape) in _RANKED_FILE_LAYOUT.items():
        record = files[name]
        expected = dict(bytes=nbytes, sha256=record["sha256"])
        if shape is not None:
            expected.update(shape=shape, dtype="<i8")
        if not _valid_digest(record["sha256"]) or canonical_json(record) != canonical_json(expected):
            raise ArtifactError(f"C3_PLACEMENT_BINDING: invalid byte coverage or digest for {name}.")


def _validate_pack_placement(manifest):
    schema, placement = manifest["schema"], manifest["placement"]
    resident = placement["resident_count"]
    if schema == EXPERT_PACK_SCHEMA:
        if (type(resident) is not int or not 0 <= resident <= 256
                or canonical_json(placement) != canonical_json(dict(
                    rule="per_layer_prefix", id_intervals="half_open", resident_count=resident, cold_count=256-resident,
                    resident_ids=[0, resident], cold_ids=[resident, 256]))
                or "placement_binding_sha256" in manifest
                or manifest["image_order"] != ["layer", "expert_id", "component", "row", "block"]):
            raise ArtifactError("Expert bank manifest has invalid prefix tier placement.")
        return
    if schema != RANKED_EXPERT_PACK_SCHEMA:
        raise ArtifactError(f"Unsupported expert bank packing schema {schema!r}.")
    if manifest.keys() != _RANKED_PACK_FIELDS:
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked packing manifest has unexpected or missing fields.")
    if (manifest["image_order"] != ["layer", "physical_slot", "component", "row", "block"]
            or manifest["placement_binding_sha256"] != placement_binding_sha256(manifest)):
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked packing manifest digest or image order differs.")
    _validate_ranked_files(manifest["files"])
    profile, counts, prefix = (placement[key] for key in ("profile", "counts", "prefix"))
    if (set(profile) != {"schema", *ROUTE_PROFILE_HASH_KEYS}
            or profile["schema"] != ROUTE_PROFILE_SCHEMA
            or any(not _valid_digest(profile[key]) for key in ROUTE_PROFILE_HASH_KEYS)
            or profile["gguf_sha256"] != manifest["source"]["sha256"]
            or profile["counts_sha256"] != json_sha256(counts)):
        raise ArtifactError("C3_PLACEMENT_BINDING: frozen route profile or counts differ.")
    if (set(prefix) != {"schema", "manifest_sha256", "files"} or prefix["schema"] != EXPERT_PACK_SCHEMA
            or not _valid_digest(prefix["manifest_sha256"])):
        raise ArtifactError("C3_PLACEMENT_BINDING: invalid prefix control pin.")
    _validate_ranked_files(prefix["files"])
    try:
        selection = select_ranked_experts(counts)
    except ValueError as error:
        raise ArtifactError(f"C3_PLACEMENT_BINDING: {error}") from error
    layer_total = sum(counts[0])
    if layer_total == 0 or layer_total % 8 or any(sum(row) != layer_total for row in counts):
        raise ArtifactError("C3_PLACEMENT_BINDING: layer counts differ from the selected top-eight census.")
    expected = dict(**selection, profile=profile, profile_sha256=json_sha256(profile), counts=counts,
                    counts_sha256=profile["counts_sha256"], selection_sha256=json_sha256(selection), prefix=prefix)
    if canonical_json(placement) != canonical_json(expected):
        raise ArtifactError("C3_PLACEMENT_BINDING: selection differs from the frozen counts.")


def nvfp4_bank(layout):
    """Bind the IR to the deterministic placement and packed representation."""
    digest = json_sha256({"schema": NVFP4_PACK_SCHEMA, "layout": layout.to_data()})
    resident = layout.total_resident_count
    cold = layout.num_layers * layout.num_experts - resident
    return ExpertBank(digest, resident * layout.slot_bytes, cold * layout.slot_bytes, layout)


def nvfp4_bank_tables(layout):
    descriptors, offsets = bytearray(), bytearray()
    resident_begin = cold_begin = 0
    fields = tuple(value for component in layout.components for value in component)
    for layer in range(layout.num_layers):
        resident = frozenset(layout.resident_experts(layer))
        resident_size = len(resident) * layout.slot_bytes
        cold_size = (layout.num_experts - len(resident)) * layout.slot_bytes
        descriptors.extend(struct.pack("<18q", 2, layout.expert_bytes, resident_begin, resident_size,
                                       cold_begin, cold_size, *fields))
        resident_begin += resident_size
        cold_begin += cold_size
        resident_offset = cold_offset = 0
        for expert in range(layout.num_experts):
            if expert in resident:
                offsets.extend(struct.pack("<2q", resident_offset, -1))
                resident_offset += layout.slot_bytes
            else:
                offsets.extend(struct.pack("<2q", -1, cold_offset))
                cold_offset += layout.slot_bytes
    return bytes(descriptors), bytes(offsets)


def pack_modelopt_expert_bank(artifact, bank, checkpoint, prefix):
    """Copy the per-expert code and scale ranges into immutable packed tiers."""
    from contextlib import ExitStack
    from flagmega.importer.qwen4_moe.modelopt import expert_ranges

    directory = Path(artifact) / "assets" / "expert-bank" / bank.manifest_sha256
    directory.parent.mkdir(parents=True, exist_ok=True)
    layout = bank.nvfp4
    keys = frozenset(checkpoint.keys)
    reuse = directory.is_dir()
    with tempfile.TemporaryDirectory(prefix=".modelopt-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "bank"
        staging.mkdir()
        checksums = [hashlib.sha256(), hashlib.sha256()]
        identities = {}
        with ExitStack() as stack:
            writers = [] if reuse else [stack.enter_context((staging / EXPERT_BANK_FILES[name]).open("wb"))
                                        for name in EXPERT_IMAGE_ROOTS]
            readers = {}
            payload = bytearray(layout.slot_bytes)
            for layer in range(layout.num_layers):
                resident = frozenset(layout.resident_experts(layer))
                for expert in range(layout.num_experts):
                    tier = int(expert not in resident)
                    ranges = expert_ranges(checkpoint, prefix, layer, expert, layout.projection_shapes, keys)
                    for (offset, _, _, _), spans in zip(layout.components, ranges, strict=True):
                        for span in spans:
                            if span.path not in readers:
                                identities[span.path] = file_identity(span.path)
                                readers[span.path] = stack.enter_context(span.path.open("rb"))
                            source = readers[span.path]
                            source.seek(span.offset)
                            if source.readinto(memoryview(payload)[offset:offset + span.nbytes]) != span.nbytes:
                                raise ArtifactError(f"Short ModelOpt expert tensor read from {span.path}.")
                            offset += span.nbytes
                    if writers:
                        writers[tier].write(payload)
                    checksums[tier].update(payload)
        if any(file_identity(path) != identity for path, identity in identities.items()):
            raise ArtifactError("A ModelOpt expert source changed during packing.")
        files = {}
        for name, size, checksum in zip(EXPERT_IMAGE_ROOTS, (bank.resident_bytes, bank.cold_bytes),
                                        checksums, strict=True):
            file = EXPERT_BANK_FILES[name]
            files[file] = dict(bytes=size, sha256=checksum.hexdigest())
        for name, data in zip(("layer_desc", "expert_offsets"), nvfp4_bank_tables(layout), strict=True):
            file = EXPERT_BANK_FILES[name]
            (staging / file).write_bytes(data)
            files[file] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                               shape=list(bank.roots[name].shape), dtype="<i8")
        manifest = dict(schema=NVFP4_PACK_SCHEMA, layout=layout.to_data(), files=files)
        (staging / "manifest.json").write_bytes(canonical_json(manifest))
        descriptor = _bank_asset_records(bank, manifest)
        for path in staging.iterdir():
            path.chmod(0o444)
        if not reuse:
            try:
                staging.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
                reuse = True
        if reuse:
            # The hashes above are computed from this checkpoint's expert bytes.
            paths, _ = read_expert_bank_assets(artifact, descriptor, bank)
            _verify_bank_images(paths, descriptor)
    return descriptor, _bank_sections(artifact, bank, descriptor, NVFP4_PACK_SCHEMA)


def expert_bank_request(path):
    """Build the compiler metadata from the original D1a packing manifest."""
    bank, _ = _read_expert_pack(path)
    return bank.to_data()


def _read_expert_pack(path):
    try:
        raw = Path(path).read_bytes()
        manifest = strict_json_loads(raw)
        files = manifest["files"]
        if manifest["schema"] == NVFP4_PACK_SCHEMA:
            if set(manifest) != {"schema", "layout", "files"}:
                raise ArtifactError("Invalid ModelOpt expert bank manifest fields.")
            bank = nvfp4_bank(NVFP4ExpertLayout(**manifest["layout"]))
            for name, size in zip(EXPERT_IMAGE_ROOTS, (bank.resident_bytes, bank.cold_bytes), strict=True):
                record = files[EXPERT_BANK_FILES[name]]
                if set(record) != {"bytes", "sha256"} or type(record["bytes"]) is not int or record["bytes"] != size:
                    raise ArtifactError("ModelOpt expert bank image differs from its layout.")
        else:
            _validate_pack_placement(manifest)
            bank = ExpertBank.from_data({
                "schema": EXPERT_BANK_SCHEMA,
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                "resident_bytes": files["resident.bin"]["bytes"],
                "cold_bytes": files["cold.bin"]["bytes"],
            })
        if set(files) != {EXPERT_BANK_FILES[name] for name in EXPERT_BANK_FILES if name != "iq3s_grid"}:
            raise ArtifactError("Expert bank pack must contain exactly two images and two tables.")
        for name in files:
            if not _valid_digest(files[name]["sha256"]):
                raise ArtifactError(f"Expert bank asset {name!r} requires a SHA-256.")
        for name in ("layer_desc", "expert_offsets"):
            row = files[EXPERT_BANK_FILES[name]]
            root = bank.roots[name]
            if (type(row["bytes"]) is not int or row["bytes"] != root.nbytes or row["dtype"] != "<i8"
                    or not _valid_shape(row["shape"]) or row["shape"] != list(root.shape)):
                raise ArtifactError(f"Expert bank table {name!r} has an invalid file type or extent.")
    except (OSError, ValueError, TypeError, KeyError, IndexError, IRVerificationError) as error:
        raise ArtifactError(f"Invalid expert bank packing manifest: {error}") from error
    return bank, manifest


def expert_pack_layer_encodings(layer_id):
    """Encodings pinned by the existing C3 expert pack schema."""
    return ("IQ4_XS" if layer_id == 39 else "IQ3_S",
            "Q6_K" if layer_id in (34, 38, 39) else "IQ4_XS")


def validate_expert_bank_tables(manifest, layer_desc, expert_offsets):
    """Verify every descriptor and offset against the packed placement."""
    if manifest["schema"] == NVFP4_PACK_SCHEMA:
        expected = nvfp4_bank_tables(NVFP4ExpertLayout(**manifest["layout"]))
        if (layer_desc, expert_offsets) != expected:
            raise ArtifactError("ModelOpt expert descriptors or tier offsets differ from the verified layout.")
        return
    from flagmega.ir.ops.nn.moe.routed_experts import BLOCK_BYTES, ENCODING_IDS, STAGE_SLOT_BYTES

    try:
        _validate_expert_bank_tables(manifest, layer_desc, expert_offsets,
                                     BLOCK_BYTES, ENCODING_IDS, STAGE_SLOT_BYTES)
    except (KeyError, IndexError, TypeError, ValueError, struct.error) as error:
        raise ArtifactError(f"Malformed expert bank layout: {error}") from error


def _validate_expert_bank_tables(manifest, layer_desc, expert_offsets,
                                 block_bytes, encoding_ids, slot_bytes):
    if len(layer_desc) != 5760 or len(expert_offsets) != 163840:
        raise ArtifactError("Expert bank tables must have the exact C3 byte sizes.")
    if (manifest["layer_desc_fields"] != ["version", "expert_bytes", "resident_begin", "resident_bytes", "cold_begin", "cold_bytes"]
            or manifest["component_fields"] != ["component_offset", "component_bytes", "row_stride_bytes", "ggml_encoding_id"]
            or manifest["expert_offsets_fields"] != ["resident_offset", "cold_offset"]
            or manifest["component_order"] != ["gate", "up", "down"]
            or manifest["expert_image_transform"] != "identity"
            or manifest["tier_begins_relative_to"] != "image_root"
            or manifest["expert_offsets_relative_to"] != "layer_slab"
            or canonical_json(manifest["alignment_bytes"]) != canonical_json(
                dict(layer_slabs=4096, expert_starts=128, component_starts=128,
                     stage_slot_starts=128, descriptor_roots=8))
            or canonical_json(manifest["stage"]) != canonical_json(
                dict(slots=8, slot_bytes=slot_bytes, bytes=8 * slot_bytes, index="route_rank", stream="serialized"))
            or len(manifest["layers"]) != 40):
        raise ArtifactError("Expert bank manifest differs from the C3 layout.")
    _validate_pack_placement(manifest)
    placement = manifest["placement"]
    resident = placement["resident_count"]
    ranked = manifest["schema"] == RANKED_EXPERT_PACK_SCHEMA
    if ranked:
        for name, data in (("layer_desc.bin", layer_desc), ("expert_offsets.bin", expert_offsets)):
            if hashlib.sha256(data).hexdigest() != manifest["files"][name]["sha256"]:
                raise ArtifactError(f"C3_ASSET_HASH: {name} differs from its packing record.")
        prefix_files = placement["prefix"]["files"]
        if hashlib.sha256(layer_desc).hexdigest() != prefix_files["layer_desc.bin"]["sha256"]:
            raise ArtifactError("C3_FROZEN_TABLE: descriptor differs from the pinned prefix descriptor.")
        prefix_pairs = hashlib.sha256()
    source = manifest["source"]
    records = source["tensors"]
    if (not _valid_digest(source["sha256"]) or source["format"] != "GGUF v3 little endian"
            or type(source["bytes"]) is not int or not 0 < source["bytes"] <= I64_MAX
            or type(source["data_start_offset"]) is not int
            or not 0 <= source["data_start_offset"] <= source["bytes"]
            or type(source["tensor_count"]) is not int or source["tensor_count"] != len(records)
            or not isinstance(source["path"], str)):
        raise ArtifactError("Expert bank GGUF provenance has invalid size, digest or source inventory.")
    if manifest["identity"] != expert_pack_identity(manifest):
        raise ArtifactError("Expert bank placement identity differs from its packing provenance.")
    source_end = source["data_start_offset"]
    by_key = {}
    for record in sorted(records, key=lambda record: record["byte_offset"]):
        begin, size, key = record["byte_offset"], record["bytes"], record["logical_key"]
        if (type(begin) is not int or type(size) is not int or size <= 0 or not source_end <= begin
                or size > source["bytes"] - begin or key is not None and key in by_key):
            raise ArtifactError("Expert bank source spans overlap or exceed the GGUF image.")
        source_end = begin + size
        if key is not None:
            by_key[key] = record
    sizes = [manifest["files"][EXPERT_BANK_FILES[name]]["bytes"] for name in EXPERT_IMAGE_ROOTS]
    ends = [0, 0]
    pairs = struct.iter_unpack("<2q", expert_offsets)
    for layer, row in enumerate(struct.iter_unpack("<18q", layer_desc)):
        version, size, *tiers = row[:6]
        gate, down = expert_pack_layer_encodings(layer)
        components = []
        keys = []
        extent = 0
        for index, (name, fmt, n, k) in enumerate(zip(
                ("gate", "up", "down"), (gate, gate, down), (512, 512, 2048), (2048, 2048, 512), strict=True)):
            stride = k // 256 * block_bytes[fmt]
            component = [extent, n * stride, stride, encoding_ids[fmt]]
            if list(row[6 + index * 4:10 + index * 4]) != component or extent % 128:
                raise ArtifactError(f"Expert bank layer {layer} has an invalid {name} component.")
            key = f"model.layers.{layer}.mlp.experts.{name}_proj"
            record = by_key[key]
            if (record["bytes"] != 256 * n * stride or type(record["ggml_type_id"]) is not int
                    or record["ggml_type_id"] != encoding_ids[fmt]
                    or any(type(dim) is not int for dim in record["ggml_shape"])
                    or record["ggml_shape"] != [k, n, 256] or record["transform"] != "identity"
                    or record["byte_offset"] % 2):
                raise ArtifactError(f"Expert bank source span {key!r} differs from its component.")
            keys.append(key)
            components.append(component)
            extent += n * stride
        if version != 1 or size != extent or size > slot_bytes:
            raise ArtifactError(f"Expert bank layer {layer} has invalid version or expert extent.")
        for tier, (begin, count, experts) in enumerate(zip(tiers[::2], tiers[1::2],
                                                           (resident, 256-resident), strict=True)):
            if begin != ends[tier] or begin % 4096 or count != experts * size or count > sizes[tier] - begin:
                raise ArtifactError(f"Expert bank layer {layer} tier {tier} overlaps or exceeds its arena.")
            ends[tier] = begin + count
        expected_layer = dict(layer_id=layer, header=list(row[:6]), components=components, source_keys=keys)
        if canonical_json(manifest["layers"][layer]) != canonical_json(expected_layer):
            raise ArtifactError(f"Expert bank layer {layer} descriptor differs from its manifest.")
        expected = [(expert * size, -1) if expert < resident else (-1, (expert - resident) * size)
                    for expert in range(256)]
        if ranked:
            for pair in expected:
                prefix_pairs.update(struct.pack("<2q", *pair))
            for promoted, demoted in placement["swap_pairs"][layer]:
                expected[promoted], expected[demoted] = expected[demoted], expected[promoted]
            owners = (set(), set())
            actual = [next(pairs) for _ in range(256)]
            for expert, (first, second) in enumerate(actual):
                tier = int(first == -1)
                offset, sentinel = (second, first) if tier else (first, second)
                if (sentinel != -1 or not 0 <= offset <= tiers[2 * tier + 1] - size
                        or offset % size or offset in owners[tier]):
                    raise ArtifactError(f"C3_SLOT_OWNERSHIP: invalid or duplicate slot in layer {layer}, expert {expert}.")
                owners[tier].add(offset)
            if (len(owners[0]), len(owners[1])) != (resident, 256 - resident):
                raise ArtifactError(f"C3_SLOT_OWNERSHIP: missing tier slots in layer {layer}.")
            for expert, (pair, frozen) in enumerate(zip(actual, expected, strict=True)):
                if pair != frozen:
                    raise ArtifactError(f"C3_FROZEN_TABLE: layer {layer}, expert {expert} has {pair}, expected {frozen}.")
            continue
        for expert in range(256):
            first, second = next(pairs)
            if ((first >= 0 and second != -1) or (second >= 0 and first != -1)
                    or max(first, second) < 0):
                raise ArtifactError(f"Expert bank layer {layer} expert {expert} requires one offset and sentinel -1.")
            if first >= tiers[1] or second >= tiers[3]:
                raise ArtifactError(f"Expert bank layer {layer} expert {expert} offset is out of range.")
            if (first, second) != expected[expert]:
                raise ArtifactError(f"Expert bank layer {layer} expert {expert} offsets differ from dense packed placement.")
    if ends != sizes:
        raise ArtifactError("Expert bank layer slabs do not reach their declared arena extents.")
    if ranked and prefix_pairs.hexdigest() != prefix_files["expert_offsets.bin"]["sha256"]:
        raise ArtifactError("C3_FROZEN_TABLE: reconstructed prefix offsets differ from the pinned prefix table.")


def _bank_asset_records(bank, manifest):
    directory = f"assets/expert-bank/{bank.manifest_sha256}"
    records = {}
    for name, root in bank.roots.items():
        record = {**root.to_data(), "nbytes": root.nbytes}
        file = EXPERT_BANK_FILES.get(name)
        if file is not None:
            asset = (dict(bytes=root.nbytes, sha256=IQ3S_GRID_SHA256)
                     if name == "iq3s_grid" else manifest["files"][file])
            record.update(path=f"{directory}/{file}", file_nbytes=asset["bytes"], sha256=asset["sha256"])
        records[name] = record
    return dict(schema=EXPERT_BANK_SCHEMA, packing_manifest=f"{directory}/manifest.json", roots=records)


def _bank_sections(artifact, bank, descriptor, packing_schema):
    manifest = resolve_artifact_path(artifact, descriptor["packing_manifest"])
    sections = [record_section(artifact, manifest, name="expert_bank.manifest", kind=packing_schema,
                               known_sha256=bank.manifest_sha256 if bank.nvfp4 is None else hash_file(manifest),
                               known_nbytes=manifest.stat().st_size)]
    for name, root in descriptor["roots"].items():
        if "path" in root:
            sections.append(record_section(artifact, resolve_artifact_path(artifact, root["path"]),
                                           name=f"expert_bank.{name}", kind=f"expert_bank.{root['provenance']}/v1",
                                           known_sha256=root["sha256"], known_nbytes=root["file_nbytes"]))
    return sections


def _verified_bank_tables(paths, descriptor, manifest):
    payloads = {}
    names = ("layer_desc", "expert_offsets")
    if "iq3s_grid" in paths:
        names += ("iq3s_grid",)
    for name in names:
        data = paths[name].read_bytes()
        record = descriptor["roots"][name]
        if len(data) != record["file_nbytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ArtifactError(f"C3_ASSET_HASH: expert bank {name!r} size or hash differs from its manifest.")
        payloads[name] = data
    validate_expert_bank_tables(manifest, payloads["layer_desc"], payloads["expert_offsets"])
    return payloads


def read_expert_bank_assets(artifact, descriptor, bank):
    """Resolve relocatable paths and read a verified, immutable table snapshot."""
    paths, payloads, _ = _read_bound_expert_bank(artifact, descriptor, bank)
    return paths, payloads


def _read_bound_expert_bank(artifact, descriptor, bank, *, pins=None):
    if not isinstance(descriptor, Mapping) or descriptor.get("schema") != EXPERT_BANK_SCHEMA:
        raise ArtifactError("Executable expert bank requires its artifact storage manifest.")
    manifest_path = resolve_artifact_path(artifact, str(descriptor.get("packing_manifest", "")))
    packed_bank, manifest = _read_expert_pack(manifest_path)
    if packed_bank != bank:
        raise ArtifactError("C3_ASSET_HASH: packing manifest differs from the compiled expert bank binding.")
    if pins is not None:
        verify_expert_pack_pins(manifest, bank.manifest_sha256, pins)
    if canonical_json(descriptor) != canonical_json(_bank_asset_records(bank, manifest)):
        raise ArtifactError("Expert bank artifact roots differ from the packed image and IR binding.")
    paths = {name: resolve_artifact_path(artifact, record["path"])
             for name, record in descriptor["roots"].items() if "path" in record}
    try:
        payloads = _verified_bank_tables(paths, descriptor, manifest)
    except OSError as error:
        raise ArtifactError(f"Cannot read expert bank tables: {error}") from error
    return paths, payloads, manifest["schema"]


def verify_expert_bank_assets(artifact, descriptor, bank, sections, *, verify_images, pins=None):
    paths, _, schema = _read_bound_expert_bank(artifact, descriptor, bank, pins=pins)
    expected_sections = {section.name: section for section in _bank_sections(artifact, bank, descriptor, schema)}
    if expected_sections != {name: section for name, section in sections.items() if name.startswith("expert_bank.")}:
        raise ArtifactError("Expert bank sections differ from the typed artifact roots.")
    if verify_images:
        _verify_bank_images(paths, descriptor)


def _verify_bank_images(paths, descriptor):
    for name in EXPERT_IMAGE_ROOTS:
        path = paths[name]
        root = descriptor["roots"][name]
        try:
            matches = path.stat().st_size == root["file_nbytes"] and hash_file(path) == root["sha256"]
        except OSError as error:
            raise ArtifactError(f"C3_ASSET_HASH: cannot read expert bank image {name!r}.") from error
        if not matches:
            raise ArtifactError(f"C3_ASSET_HASH: expert bank image {name!r} size or hash differs from its manifest.")


def snapshot_expert_bank(artifact, bank, manifest_path, grid_path, *, require_reflink, pins=None):
    """Publish the verified bank roots as one immutable, relative generation."""
    from flagmega.artifacts.rdata import _clone_file

    if manifest_path is None or grid_path is None:
        raise ArtifactError("Expert bank publication requires the D1a packing manifest and IQ3_S grid.")
    manifest_path = Path(manifest_path).resolve()
    packed_bank, manifest = _read_expert_pack(manifest_path)
    if packed_bank != bank:
        raise ArtifactError("C3_ASSET_HASH: packing manifest differs from the compiled placement binding.")
    schema = manifest["schema"]
    if schema == RANKED_EXPERT_PACK_SCHEMA:
        verify_expert_pack_pins(manifest, bank.manifest_sha256, pins)
    elif pins is not None:
        raise ArtifactError("C3_PLACEMENT_BINDING: ranked run pins require an explicit placement.")
    descriptor = _bank_asset_records(bank, manifest)
    directory = (Path(artifact) / descriptor["packing_manifest"]).parent
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "bank"
        staging.mkdir()
        paths = {}
        for name, file in EXPERT_BANK_FILES.items():
            source = Path(grid_path) if name == "iq3s_grid" else manifest_path.parent / file
            paths[name] = staging / file
            _clone_file(source, paths[name], require_reflink=require_reflink and name in EXPERT_IMAGE_ROOTS)
        _clone_file(manifest_path, staging / "manifest.json")
        if hash_file(staging / "manifest.json") != bank.manifest_sha256:
            raise ArtifactError("C3_ASSET_HASH: packing manifest changed during publication.")
        _verified_bank_tables(paths, descriptor, manifest)
        _verify_bank_images(paths, descriptor)
        paths["cold_mapped_base"].chmod(0o444)
        if schema == RANKED_EXPERT_PACK_SCHEMA:
            for path in staging.iterdir():
                path.chmod(0o444)
        try:
            staging.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            existing_paths, _ = read_expert_bank_assets(artifact, descriptor, bank)
            _verify_bank_images(existing_paths, descriptor)
    return descriptor, _bank_sections(artifact, bank, descriptor, schema)


def _physical_byte_shape(value_type):
    tensor = tensor_of(value_type)
    dtype = tensor.dtype
    scalar = dtype.elem_type if isinstance(dtype, VectorType) else dtype
    return [*(dim.fixed_value for dim in tensor.shape),
            *(dtype.lanes if isinstance(dtype, VectorType) else ()), scalar.itemsize]


def _strip_views(nodes, node):
    seen = set()
    while node.id not in seen:
        seen.add(node.id)
        if has_ops(node.attrs):
            return None
        if node.op in {"builtin.weight", "tensors.concat"}:
            return node
        contracts = get_definition(node.op).byte_preserving_input_parameters
        if len(contracts) != 1:
            return None
        source = contracts[0].read(node.inputs)
        if not isinstance(source, str) or source not in nodes:
            return None
        node = nodes[source]
    return None


def _strides(shape):
    return [prod(shape[axis + 1:]) for axis in range(len(shape))]


def _output_source(nodes, node):
    """Compose byte views and dense permutations without evaluating values."""
    transforms = []
    seen = set()
    while node.id not in seen:
        seen.add(node.id)
        if has_ops(node.attrs):
            return None, []
        if node.op in {"builtin.weight", "tensors.concat"}:
            return node, transforms
        if node.op in {"tensors.pack", "tensors.permute"}:
            source = nodes[node.inputs[0]]
            tensor = tensor_of(source.type)
            input_shape = _physical_byte_shape(source.type)
            if node.op == "tensors.permute":
                permutation = [*node.attrs["axes"], *range(tensor.rank, len(input_shape))]
                expanded = input_shape
            else:
                from flagmega.ir.ops.tensors.pack import _pack_axes
                lanes = tuple(node.attrs["lanes"])
                axes = _pack_axes(node.attrs, len(lanes), tensor.rank)
                expanded, outer, lane_positions = [], [], {}
                for axis in range(tensor.rank):
                    factors = [(i, lane) for i, (packed_axis, lane) in enumerate(zip(axes, lanes, strict=True))
                               if packed_axis == axis]
                    outer.append(len(expanded))
                    expanded.append(input_shape[axis] // prod(lane for _, lane in factors))
                    for i, lane in factors:
                        lane_positions[i] = len(expanded)
                        expanded.append(lane)
                trailing = list(range(len(expanded), len(expanded) + len(input_shape) - tensor.rank))
                expanded.extend(input_shape[tensor.rank:])
                permutation = [*outer, *(lane_positions[i] for i in range(len(lanes))), *trailing]
            strides = _strides(expanded)
            transforms.append({"shape": _physical_byte_shape(node.type),
                               "source_strides": [strides[axis] for axis in permutation]})
            node = source
            continue
        contracts = get_definition(node.op).byte_preserving_input_parameters
        if len(contracts) != 1:
            return None, []
        source_id = contracts[0].read(node.inputs)
        if not isinstance(source_id, str) or source_id not in nodes:
            return None, []
        node = nodes[source_id]
    return None, []


def build_program(buffer, nodes, output, range_getter):
    """Prove that the complete output is an address-only source composition."""
    node, transforms = _output_source(nodes, nodes[output])
    if node is None:
        return None
    shape = _physical_byte_shape(node.type)
    if any(value <= 0 for value in shape):
        return None
    if node.op == "tensors.concat":
        axis = int(node.attrs["axis"]) % tensor_of(node.type).rank
        inputs = tuple(nodes[value] for value in node.inputs)
    else:
        # One contiguous source is the same program with one concat operand.
        axis, inputs = 0, (node,)
    operands = []
    for child in inputs:
        leaf = _strip_views(nodes, child)
        if leaf is None or leaf.op != "builtin.weight":
            return None
        key = str(leaf.attrs["key"])
        source = range_getter(key)
        if source is None:
            return None
        if source.nbytes != tensor_nbytes(tensor_of(child.type)):
            raise ArtifactError(f"Source byte count for {key!r} differs from its constant recipe.")
        operands.append({"key": key, "path": str(source.path), "offset": source.offset,
                         "nbytes": source.nbytes, "extent": _physical_byte_shape(child.type)[axis]})
    final_shape = [*buffer.shape,
                   *(buffer.dtype.lanes if isinstance(buffer.dtype, VectorType) else ()),
                   (buffer.dtype.elem_type if isinstance(buffer.dtype, VectorType) else buffer.dtype).itemsize]
    if prod(final_shape) != prod(shape):
        raise ArtifactError(f"Source layout for {buffer.id!r} changes its byte count.")
    return {"buffer": buffer.id, "shape": final_shape, "concat_shape": shape,
            "axis": axis, "operands": operands, "transforms": transforms}


def prepare_programs(module, checkpoint, buffers, destination, *, readonly_source=None, require_reflink=False):
    if readonly_source is not None:
        from flagmega.artifacts.materialized_source import prove_output_reuse
        proof = prove_output_reuse(module, readonly_source)
        programs = [{**p, "operands": [{**o, "path": str(readonly_source.path)} for o in p["operands"]]} for p in proof["programs"]]
        return _snapshot_programs(programs, readonly_source, destination, require_reflink=True)
    if (not getattr(checkpoint, "supports_source_layout", True)
            or not callable(getattr(checkpoint, "source_file_digest", None))):
        return [], []
    getter = getattr(checkpoint, "tensor_byte_range", None)
    if getter is None:
        return [], []
    recipes = {output: recipe for recipe in module.constant_recipes for output in recipe.outputs}
    programs = []
    for buffer in buffers:
        recipe = recipes.get(buffer.weight_key)
        if recipe is None:
            continue
        program = build_program(buffer, recipe.node_map, buffer.weight_key, getter)
        if program is not None:
            programs.append(program)
    if getattr(checkpoint, "references_sources", False):
        return _reference_programs(programs, checkpoint)
    return _snapshot_programs(programs, checkpoint, destination, require_reflink=require_reflink)


def _number_sources(programs, paths):
    source_indices = {path: index for index, path in enumerate(paths)}
    for program in programs:
        for operand in program["operands"]:
            operand["source"] = source_indices[operand.pop("path")]


def _reference_programs(programs, checkpoint):
    """Record the checkpoint files by absolute path and digest instead of snapshotting them into the artifact."""
    paths = sorted({operand["path"] for p in programs for operand in p["operands"]})
    sources = []
    for name in paths:
        source = Path(name).resolve()
        stat = source.stat()
        before = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        digest = checkpoint.source_file_digest(Path(name))
        stat = source.stat()
        if before != (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns):
            raise ArtifactError(f"Source {source} changed while recording its digest.")
        sources.append({"external": str(source), "nbytes": before[2], "sha256": digest})
    _number_sources(programs, paths)
    return programs, sources


def _snapshot_programs(programs, checkpoint, destination, *, require_reflink=False):
    paths = sorted({operand["path"] for p in programs for operand in p["operands"]})
    if not paths:
        return [], []
    from flagmega.artifacts.rdata import _clone_file
    def snapshot(item, staging):
        index, name = item
        source = Path(name)
        before = file_identity(source)
        digest = checkpoint.source_file_digest(source)
        relative = f"sources/{index:04d}.bin"
        target = destination / relative
        existing = file_identity(target) if not require_reflink and target.is_file() else None
        if (existing is not None and existing[2] == before[2]
                and verified_source_digest(target, digest, hash_file) == digest):
            snapshot, identity = target, existing
        else:
            snapshot = staging / target.name
            _clone_file(source, snapshot, require_reflink=require_reflink)
            identity = file_identity(snapshot)
        if file_identity(source) != before:
            raise ArtifactError(f"Source {source} changed while snapshotting readonly data.")
        return ({"path": relative, "nbytes": before[2], "sha256": digest}, snapshot, identity)

    with tempfile.TemporaryDirectory(prefix=".rdata-source-snapshots-", dir=destination) as temporary:
        staging = Path(temporary)
        with ThreadPoolExecutor(max_workers=min(32, len(paths)), thread_name_prefix="flagmega-source-snapshot") as workers:
            snapshots = list(workers.map(lambda item: snapshot(item, staging), enumerate(paths)))
        (destination / "sources").mkdir(exist_ok=True)
        sources = []
        for source, snapshot, identity in snapshots:
            path = destination / source["path"]
            if path != snapshot:
                os.replace(snapshot, path)
            relocated = file_identity(path)
            # Rename may change ctime, but cannot change the copied bytes.
            # Bind the copy proof to the final version only after checking the
            # same inode, size and data-modification time survived relocation.
            if (relocated != identity if snapshot == path else relocated[:4] != identity[:4]):
                raise ArtifactError(f"Readonly source snapshot changed while publishing: {path}.")
            remember_snapshot_digest(path, source["sha256"], relocated)
            sources.append(source)
    _number_sources(programs, paths)
    return programs, sources


def source_file(root, source):
    """Path of one rdata source. A source is a snapshot inside the artifact ("path", relative to its assets) or, for a
    checkpoint referenced in place (GGUFCheckpoint.references_sources), the checkpoint file itself ("external", an
    absolute path). Both record the file's SHA-256 and size; loading checks them, so a moved or changed file fails."""
    if not isinstance(source, Mapping):
        raise ArtifactError("Rdata source descriptor is invalid.")
    external = source.get("external")
    if external is not None:
        if "path" in source or not isinstance(external, str) or not os.path.isabs(external):
            raise ArtifactError("Rdata external source must name one absolute file and no snapshot.")
        path = Path(external)
        if not path.exists():
            # A build made on another host (x86 with the Hexagon tools) runs where the checkpoint has another
            # directory: FLAGMEGA_SOURCE_PATH lists where to look for a file of the same name and size. Its SHA-256
            # is checked as for the recorded path.
            for directory in os.environ.get("FLAGMEGA_SOURCE_PATH", "").split(os.pathsep):
                candidate = Path(directory) / path.name if directory else None
                if candidate is not None and candidate.is_file() and candidate.stat().st_size == source.get("nbytes"):
                    return candidate.resolve()
        return path.resolve()
    return resolve_artifact_path(root, str(source.get("path", "")))


def source_name(source):
    return source.get("external") or source.get("path")


def component_layouts(buffer, chip):
    """Yield dense byte-coordinate maps, in physical block-owner order."""
    if buffer.distributed_storage_kind is not DistributedBufferStorageKind.COMPACT_PER_CHIP:
        yield buffer.offset, [*buffer.shape,
                              *(buffer.dtype.lanes if isinstance(buffer.dtype, VectorType) else ()),
                              (buffer.dtype.elem_type if isinstance(buffer.dtype, VectorType) else buffer.dtype).itemsize], []
        return
    distributed = buffer.distributed_type
    chip_axes = chip_owner_axes(distributed)
    chip_coords = unravel_placement_index(chip, tuple(distributed.placement.hierarchy[a] for a in chip_axes))
    coordinates = [0] * distributed.placement.rank
    for axis, value in zip(chip_axes, chip_coords, strict=True):
        coordinates[axis] = value
    block_axes = block_owner_axes(distributed)
    for owner, block in enumerate(product(*(range(distributed.placement.hierarchy[a]) for a in block_axes))):
        coords = list(coordinates)
        for axis, value in zip(block_axes, block, strict=True):
            coords[axis] = value
        descriptor = local_shard_descriptor(distributed, tuple(coords))
        maps = []
        for axis in descriptor.axes:
            stages = []
            for stage in reversed(axis.stages):
                distribution = stage.stage.distribution
                stages.append((int(stage.linear_shard_index.fixed_value),
                               distribution.block_size if isinstance(distribution, BlockCyclicSplit) else 0,
                               stage.shard_count, int(stage.local_capacity.fixed_value)))
            maps.append((int(axis.active_extent.fixed_value), tuple(stages)))
        dtype = buffer.dtype
        shape = [*buffer.component_shape, *(dtype.lanes if isinstance(dtype, VectorType) else ()),
                 (dtype.elem_type if isinstance(dtype, VectorType) else dtype).itemsize]
        yield buffer.offset + owner * buffer.component_stride_bytes, shape, maps


def program_ranges(buffer):
    return [(offset, prod(shape)) for offset, shape, _ in component_layouts(buffer, 0)]


def content_digest(index):
    table = {key: value for key, value in index.items() if key != "sha256"}
    table["domain"] = SOURCE_LAYOUT_DIGEST
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_source_layout(root, index, module, *, segment, verify_bytes, reuse_source_proofs=False):
    """Validate source/program geometry even when payload auditing is deferred."""
    if index.get("digest_kind") != SOURCE_LAYOUT_DIGEST or index.get("sha256") != content_digest(index):
        raise ArtifactError("Rdata source layout digest does not match its index.")
    count, size = int(index["chip_count"]), int(index["segment_nbytes"])
    if segment is not None and not 0 <= segment < count:
        raise ArtifactError("Rdata source layout chip segment is out of range.")
    sources, programs, chunks = index.get("sources"), index.get("programs"), index.get("segment_chunks")
    if not isinstance(sources, list) or not isinstance(programs, list) or not isinstance(chunks, list) or len(chunks) != count:
        raise ArtifactError("Rdata source layout tables are invalid.")
    paths = []
    for source in sources:
        if not isinstance(source, dict) or not _valid_digest(source.get("sha256")):
            raise ArtifactError("Rdata source digest is invalid.")
        path = source_file(root, source)
        if not path.is_file() or path.stat().st_size != source.get("nbytes") or path in paths:
            raise ArtifactError("Rdata source snapshot is missing, duplicated or has an invalid size.")
        paths.append(path)
    ranges = []
    seen = set()
    for program in programs:
        buffer_id = program.get("buffer")
        if buffer_id in seen:
            raise ArtifactError("Rdata source program buffer is duplicated.")
        seen.add(buffer_id)
        shape, concat_shape, axis = program.get("shape"), program.get("concat_shape"), program.get("axis")
        if (not _valid_shape(shape) or not _valid_shape(concat_shape) or type(axis) is not int
                or not 0 <= axis < len(concat_shape) or prod(shape) != prod(concat_shape)):
            raise ArtifactError("Rdata source program shape or axis is invalid.")
        transforms = program.get("transforms")
        if not isinstance(transforms, list):
            raise ArtifactError("Rdata source transforms must be a list.")
        for transform in transforms:
            dims, strides = transform.get("shape"), transform.get("source_strides")
            if (not _valid_shape(dims) or not isinstance(strides, list) or len(dims) != len(strides)
                    or any(type(stride) is not int or stride <= 0 for stride in strides)
                    or prod(dims) != prod(shape)):
                raise ArtifactError("Rdata source transform has invalid byte geometry.")
            cursor = 1
            for stride, extent in sorted((stride, extent) for stride, extent in zip(strides, dims) if extent != 1):
                if stride != cursor:
                    raise ArtifactError("Rdata source transform is not a bijective byte layout.")
                cursor *= extent
        operands = program.get("operands")
        if not isinstance(operands, list) or not operands:
            raise ArtifactError("Rdata source program requires operands.")
        extent = 0
        for operand in operands:
            source, offset, nbytes, length = (operand.get(k) for k in ("source", "offset", "nbytes", "extent"))
            if (any(type(value) is not int for value in (source, offset, nbytes, length))
                    or not 0 <= source < len(sources) or offset < 0 or nbytes <= 0 or length <= 0
                    or offset + nbytes > sources[source]["nbytes"]
                    or nbytes * concat_shape[axis] != prod(concat_shape) * length):
                raise ArtifactError("Rdata source operand range is invalid.")
            extent += length
        if extent != concat_shape[axis]:
            raise ArtifactError("Rdata source concat operands do not cover its axis.")
        for offset, nbytes in program.get("ranges", []):
            if type(offset) is not int or type(nbytes) is not int or offset < 0 or nbytes <= 0 or offset + nbytes > size:
                raise ArtifactError("Rdata source destination range is invalid.")
            ranges.append((offset, offset + nbytes))
    for table in chunks:
        coverage = list(ranges)
        for chunk in table:
            offset, nbytes = chunk.get("offset"), chunk.get("nbytes")
            if (type(offset) is not int or type(nbytes) is not int or offset < 0 or nbytes <= 0
                    or offset + nbytes > size or not _valid_digest(chunk.get("sha256"))):
                raise ArtifactError("Rdata source materialized chunk is invalid.")
            coverage.append((offset, offset + nbytes))
        cursor = 0
        for start, end in sorted(coverage):
            if start != cursor:
                raise ArtifactError("Rdata source layout coverage has an overlap or gap.")
            cursor = end
        if cursor != size:
            raise ArtifactError("Rdata source layout does not cover the complete chip segment.")
    if "materialized_sources" in index:
        from flagmega.artifacts.materialized_source import validate_materialized_source_table
        validate_materialized_source_table(index, module)
    elif module is not None:
        from flagmega.ir import verify_buffer_plan
        buffers = verify_buffer_plan(module).buffer_map
        recipes = {output: recipe for recipe in module.constant_recipes for output in recipe.outputs}
        for program in programs:
            buffer = buffers.get(program["buffer"])
            if buffer is None or buffer.weight_key not in recipes:
                raise ArtifactError("Rdata source program does not name a constant recipe buffer.")
            bindings = {operand["key"]: SimpleNamespace(path=paths[operand["source"]], offset=operand["offset"], nbytes=operand["nbytes"])
                        for operand in program["operands"]}
            expected = build_program(buffer, recipes[buffer.weight_key].node_map, buffer.weight_key, bindings.get)
            if expected is None:
                raise ArtifactError("Rdata source program defers a numeric constant operation.")
            for operand in expected["operands"]:
                operand["source"] = paths.index(Path(operand.pop("path")))
            expected["ranges"] = [list(pair) for pair in program_ranges(buffer)]
            if expected != program:
                raise ArtifactError("Rdata source program differs from its constant recipe or buffer layout.")
    if verify_bytes:
        def audit(item):
            path, source = item
            actual = (verified_source_digest(path, source["sha256"], hash_file)
                      if reuse_source_proofs else hash_file(path))
            if actual != source["sha256"]:
                raise ArtifactError(f"Rdata source hash mismatch: {source_name(source)}.")
        with ThreadPoolExecutor(max_workers=min(32, max(1, len(sources)))) as workers:
            list(workers.map(audit, zip(paths, sources, strict=True)))
        from flagmega.artifacts.rdata import _verify_chunk_hashes
        _verify_chunk_hashes(Path(root) / index["image"], index, segment)


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _valid_shape(value):
    return isinstance(value, list) and value and all(type(v) is int and v > 0 for v in value)
