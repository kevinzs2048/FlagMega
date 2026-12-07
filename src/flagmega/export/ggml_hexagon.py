# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Export a FlagMega Hexagon build for ggml (the ggml-flagos Hexagon provider): one manifest per part.

    python -m flagmega.export.ggml_hexagon --gguf MODEL.gguf --build BUILD [--libs LIBDIR] [--kv-layout llama] \
        [--parts 3] [--prefill-sizes 320,256,64,32,8,2]

BUILD holds the part artifacts decode-s<i> and prefill<N>-s<i>; LIBDIR/prefill<first size>-s<i>/libflagmega_programs.so
(default: BUILD) is the part's multi-program library (program 0 = decode, then the prefill sizes in the given order).
Writes BUILD/decode-s<i>/assets/ggml/{manifest.txt, init.bin, derived.bin}: everything the provider reads, so that it
needs neither FlagMega's Python runtime nor the rdata image (rdata.bin) at run time.

manifest.txt (text, one record per line; a reader refuses records it does not know):
    flagmega-ggml-manifest 2
    target <target>                             FlagMega's artifact target (hexagon-v73)
    artifact <flagmega_artifact_version> <semantic_hash of decode-s<i>>
    kv_layout <llama|paged>                     the KV layout the library's attention reads and writes
    block_count <n>                             the GGUF's (llama.cpp splits layers over n + 1)
    capacity <tokens>                           the programs' KV capacity (max_sequence_length): no chunk passes it
    library <crc32> <bytes> <basename>          zlib CRC-32 of the whole library file
    rdata <bytes>                               the rdata pool (padded to 4 KiB)
    chunk <lo> <hi>                             the rdata pieces the library takes as launch arguments, in order
    weight <name> <offset> <bytes> <crc32>      a GGUF tensor's raw bytes at rdata offset; CRC-32 of its first and last
                                                4 KiB, then the size as 8 bytes little endian (checked at load)
    derived <offset> <bytes> <derived.bin off>  a constant the compiler computed (bytes in derived.bin)
    program <id> <rows> <artifact>              a program of the library: its index and tokens per call
    flags <feature,...|->                       the launch-flag features the program honors (after its program
                                                line): skip-head/v1, embedding-panels/v1, valid-rows/v1
    arg <name> <kind> <bytes> <init.bin off|-1> <role>
                                                its launch arguments in signature order (after the program line);
                                                kind: input, state, param, result, pool.<storage>; role: a state's
                                                <state type>.<field> (e.g. paged_attention_kv_cache.seq_lens), else -
The weights' names come from matching each rdata entry's bytes with the GGUF's tensors (FlagMega keeps GGUF blocks
raw): until the Hexagon C++ target records source byte ranges in its rdata index (artifacts/source_layout.py), this
is how an entry is tied to its tensor; an entry that matches no tensor is a derived constant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import zlib
from pathlib import Path

MANIFEST_VERSION = 2
SAMPLE = 4096


class GgufFile:
    """GGUF key/values and tensor byte ranges (absolute offsets); data read on demand."""

    _SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        self.path = Path(path)
        self.f = open(path, "rb")
        if self.f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", self.f.read(20))
        if version < 2:
            raise SystemExit(f"{path}: GGUF version {version} unsupported")
        self.kv = {}
        for _ in range(n_kv):
            key = self._str()
            self.kv[key] = self._value(struct.unpack("<I", self.f.read(4))[0])
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            n_dims = struct.unpack("<I", self.f.read(4))[0]
            self.f.read(8 * n_dims)
            _, offset = struct.unpack("<IQ", self.f.read(12))
            infos.append((name, offset))
        align = self.align = int(self.kv.get("general.alignment", 32))
        start = (self.f.tell() + align - 1) // align * align
        ends = sorted(off for _, off in infos) + [self.path.stat().st_size - start]
        self.tensors = {}  # name -> (absolute offset, bytes upper bound: up to the next tensor)
        for name, off in infos:
            nxt = next(e for e in ends if e > off)
            self.tensors[name] = (start + off, nxt - off)

    def _str(self):
        n = struct.unpack("<Q", self.f.read(8))[0]
        return self.f.read(n).decode("utf-8", "replace")

    def _value(self, kind):
        if kind == 8:
            return self._str()
        if kind == 9:
            item, n = struct.unpack("<IQ", self.f.read(12))
            return [self._value(item) for _ in range(n)]
        fmt = self._SCALAR[kind]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def read(self, name, off, n):
        self.f.seek(self.tensors[name][0] + off)
        return self.f.read(n)


def sample_crc(read, nbytes):
    k = min(SAMPLE, nbytes)
    crc = zlib.crc32(read(0, k))
    crc = zlib.crc32(read(nbytes - k, k), crc)
    return zlib.crc32(struct.pack("<Q", nbytes), crc) & 0xFFFFFFFF


def file_crc(path):
    crc, size = 0, 0
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            crc = zlib.crc32(block, crc)
            size += len(block)
    return crc & 0xFFFFFFFF, size


def rdata_entries(artifact):
    """(offset, nbytes) of the artifact's rdata entries, sorted; and the image path."""
    index = json.loads((artifact / "assets" / "rdata.index.json").read_text())
    entries = sorted((int(e["offset"]), int(e["nbytes"])) for e in index["entries"])
    return entries, artifact / "assets" / "rdata.bin"


def name_entries(gguf, entries, image):
    """Each rdata entry's GGUF tensor (a tensor of that size, within the GGUF's alignment padding, whose bytes equal
    the entry's), else None (a derived constant)."""
    by_room = {}
    for name, (_, room) in gguf.tensors.items():
        by_room.setdefault(room, []).append(name)
    out = []
    with open(image, "rb") as f:
        for off, n in entries:
            f.seek(off)
            raw, found = None, None
            for room in range(n, n + gguf.align):
                for name in by_room.get(room, ()):
                    raw = raw if raw is not None else hashlib.sha256(f.read(n)).digest()
                    if hashlib.sha256(gguf.read(name, 0, n)).digest() == raw:
                        found = name
                        break
                if found:
                    break
            out.append(found)
    return out


def chunks_of(named, total):
    """The rdata pieces of a chunked library: cuts at every layer start, the end of the last layer, both ends of every
    non-layer weight and the padded end (scripts/hexagon_provider/chunkgen.py builds the library with these)."""
    layers, cuts = {}, {0}
    for off, n, name in named:
        m = re.match(r"blk\.(\d+)\.", name or "")
        if m:
            lo, hi = layers.get(int(m.group(1)), (1 << 62, 0))
            layers[int(m.group(1))] = (min(lo, off), max(hi, off + n))
        elif name is not None:
            cuts |= {off, off + n}
    spans = sorted(layers.values())
    cuts |= {lo for lo, _ in spans} | {spans[-1][1], total}
    cuts = sorted(c for c in cuts if c <= total)
    chunks = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    # The first chunk is the programs' rdata argument and holds no weight: empty when a weight starts the image (a
    # prefix part's token_embd).
    if any(off == 0 and name is not None for off, _, name in named):
        chunks.insert(0, (0, 0))
    return chunks


def program_args(artifact):
    """The launch arguments of an artifact in signature order: (name, kind, raw initial bytes or None, nbytes), as
    FlagMega's own Hexagon backend constructs them (serving/hexagon_backend.HexagonPart)."""
    import torch
    from flagmega.artifacts import load_artifact
    from flagmega.ir import RefType
    from flagmega.ir.ops.nn._paged_attention_state import (create_paged_attention_state,
                                                            paged_attention_state_config_from_type)
    from flagmega.serving.hexagon_backend import _local_type, _state_tensors

    manifest, module = load_artifact(artifact, verify_rdata_payload=False)
    binding = manifest["codegen"]["runtime_binding"]
    signature = list(binding["signature"])
    pools = {pool["name"]: pool for pool in binding["pools"]}
    entry = module.function_map[module.entry]
    host, kinds, roles, position, capacity, blocks = {}, {}, {}, 0, None, None
    for value_type in (_local_type(module.node_map[p].type) for p in entry.parameters):
        if isinstance(value_type, RefType):
            paged = None
            if value_type.name == "paged_attention_kv_cache":
                config = paged_attention_state_config_from_type(value_type)
                paged, capacity = create_paged_attention_state(config), int(config.max_sequence_length)
                blocks = int(config.num_blocks)
            tensors, kind = _state_tensors(value_type, paged), "state"
            for k, (field, _) in enumerate(value_type.fields):
                roles[signature[position + k]] = f"{value_type.name}.{field}"
        else:
            tensors = [torch.zeros(tuple(d.fixed_value for d in value_type.shape),
                                   dtype=getattr(torch, value_type.dtype.value))]
            kind = "input" if position == 0 else "param"
        for tensor in tensors:
            host[signature[position]], kinds[signature[position]] = tensor, kind
            position += 1
    outputs = [t for t in (_local_type(module.node_map[v].type) for v in entry.outputs) if not isinstance(t, RefType)]
    results = [name for name in signature[position:] if name not in pools]
    if len(results) != len(outputs):
        raise SystemExit(f"{artifact}: signature {signature} does not match {len(outputs)} entry outputs")
    for name, value_type in zip(results, outputs):
        host[name] = torch.zeros(tuple(d.fixed_value for d in value_type.shape),
                                 dtype=getattr(torch, value_type.dtype.value))
        kinds[name] = "result"
    if "last_row" in host:
        host["last_row"].fill_(int(module.metadata.get("tokens_per_call", 1)) - 1)
    args = []
    for name in signature:
        if name in pools:
            args.append((name, f"pool.{pools[name]['storage']}", None, int(pools[name]["nbytes"]), "-"))
            continue
        t = host[name].contiguous()
        raw = t.view(torch.uint8).numpy().tobytes() if t.numel() else b""
        init = raw if kinds[name] in ("state", "param") and any(raw) else None
        args.append((name, kinds[name], init, len(raw), roles.get(name, "-")))
    return manifest, int(module.metadata.get("tokens_per_call", 1)), args, (capacity, blocks)


def export_part(gguf, build, libdir, part, sizes, kv_layout):
    decode = build / f"decode-s{part}"
    artifacts = [(decode, 1)] + [(build / f"prefill{n}-s{part}", n) for n in sizes]
    library = libdir / f"prefill{sizes[0]}-s{part}" / "libflagmega_programs.so" if sizes else \
        libdir / f"decode-s{part}" / "libflagmega_programs.so"
    entries, image = rdata_entries(decode)
    total = (max(o + n for o, n in entries) + 4095) & ~4095
    names = name_entries(gguf, entries, image)
    named = [(o, n, name) for (o, n), name in zip(entries, names)]
    chunks = chunks_of(named, total)
    for lo, hi in chunks:
        for o, n, name in named:
            if name is not None and o < hi and o + n > lo and not (lo <= o and o + n <= hi):
                raise SystemExit(f"{decode}: weight {name} straddles rdata chunk [{lo}, {hi})")

    lines = [f"flagmega-ggml-manifest {MANIFEST_VERSION}"]
    init, derived = bytearray(), bytearray()
    records = []
    decode_manifest, capacity, blocks = None, None, set()
    for program, (artifact, rows) in enumerate(artifacts):
        manifest, tokens, args, (cap, nblocks) = program_args(artifact)
        blocks.add(nblocks)
        if capacity is None:
            capacity = cap
        elif cap is not None and cap != capacity:
            raise SystemExit(f"{artifact}: KV capacity {cap}, {decode.name}'s {capacity}")
        if tokens != rows:
            raise SystemExit(f"{artifact}: {tokens} tokens per call, expected {rows}")
        if decode_manifest is None:
            decode_manifest = manifest
        elif manifest["rdata"]["sha256"] != decode_manifest["rdata"]["sha256"]:
            raise SystemExit(f"{artifact}: its rdata differs from {decode.name}'s (programs of a part share one rdata)")
        records.append(f"program {program} {rows} {artifact.name}")
        flags = json.loads((artifact / "artifact.json").read_text()).get("codegen", {}).get("hexagon_launch_flags") or []
        records.append("flags " + (",".join(flags) if flags else "-"))
        for name, kind, raw, nbytes, role in args:
            off = -1
            if raw is not None:
                off = len(init)
                init += raw
            records.append(f"arg {name} {kind} {nbytes} {off} {role}")
    lines.append(f"target {decode_manifest['target']}")
    lines.append(f"artifact {decode_manifest.get('flagmega_artifact_version')} {decode_manifest.get('semantic_hash')}")
    # One KV block of the whole context is llama.cpp's KV layout ([layer][K/V][cell][kv head][dim]) as FlagMega
    # compiles it (build.py --kv-layout llama); a paged build is llama's only when its sources were rewritten for it
    # (FTT_KV_LLAMA_LAYOUT, the PoC's kvgen), which only the caller knows.
    native = blocks == {1}
    if kv_layout is None:
        kv_layout = "llama" if native else "paged"
    elif kv_layout == "paged" and native:
        raise SystemExit(f"{decode}: one KV block of the whole context is the llama layout, not paged")
    elif kv_layout == "llama" and not native:
        print(f"{decode}: KV in {sorted(blocks)} blocks declared llama: the sources must have been rewritten for it",
              file=sys.stderr)
    lines.append(f"kv_layout {kv_layout}")
    arch = gguf.kv.get("general.architecture")
    lines.append(f"block_count {gguf.kv[f'{arch}.block_count']}")
    if capacity is None:
        raise SystemExit(f"{decode}: no paged attention state (KV capacity unknown)")
    lines.append(f"capacity {capacity}")
    crc, size = file_crc(library)
    lines.append(f"library {crc:08x} {size} {library.name}")
    lines.append(f"rdata {total}")
    lines += [f"chunk {lo} {hi}" for lo, hi in chunks]
    with open(image, "rb") as f:
        for o, n, name in named:
            if name is None:
                f.seek(o)
                lines.append(f"derived {o} {n} {len(derived)}")
                derived += f.read(n)
            else:
                lines.append(f"weight {name} {o} {n} {sample_crc(lambda a, k, name=name: gguf.read(name, a, k), n):08x}")
    lines += records
    out = decode / "assets" / "ggml"
    out.mkdir(parents=True, exist_ok=True)
    (out / "init.bin").write_bytes(bytes(init))
    (out / "derived.bin").write_bytes(bytes(derived))
    tmp = out / "manifest.txt.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "manifest.txt")
    n_w = sum(1 for _, _, name in named if name is not None)
    print(f"{out}/manifest.txt: {len(artifacts)} programs, {n_w} weights, {len(named) - n_w} derived "
          f"({len(derived)} B), {len(chunks)} chunks, library {crc:08x}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--build", required=True, type=Path)
    ap.add_argument("--libs", type=Path, default=None)
    ap.add_argument("--kv-layout", default=None, choices=("llama", "paged"),
                    help="default: from the build (one KV block: llama); llama on a paged build declares sources "
                         "rewritten for llama.cpp's layout (FTT_KV_LLAMA_LAYOUT)")
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--prefill-sizes", default="320,256,64,32,8,2")
    args = ap.parse_args(argv)
    gguf = GgufFile(args.gguf)
    sizes = [int(s) for s in args.prefill_sizes.split(",") if s]
    for part in range(args.parts):
        export_part(gguf, args.build, args.libs or args.build, part, sizes, args.kv_layout)


if __name__ == "__main__":
    main()
