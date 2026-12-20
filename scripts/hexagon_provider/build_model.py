# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile a GGUF model into one Hexagon library that the ggml-flagos provider loads.

    python scripts/hexagon_provider/build_model.py --model models/qwen4-35b-a3b-q4_k_m.json --target hexagon-v81 \\
        --gguf MODEL.gguf --out OUT

The model file describes how a model is split (see ModelSpec and docs/guides/hexagon.md); no code is specific to a model.

1. Every part (a range of decoder layers) is compiled to C++ as one decode program and one program per prefill size.
2. Each part's weights are split into chunks that ggml allocates, and the sources are rewritten for them.
3. All programs are compiled and linked into OUT/<library>.
4. OUT/decode-s<i>/assets/ggml/ gets each part's manifest, and OUT/parts.txt lists the parts for the provider.

llama.cpp owns the weights and the KV cache at run time: the library holds code only. An interrupted build continues
with the programs that are missing; --force renders all of them again.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

IMPORTERS = ("ggml_decoder", "qwen4_exp")


@dataclass(frozen=True)
class ModelSpec:
    """One model file of models/. Unknown and missing fields are errors."""

    name: str
    library: str
    importer: str  # flagmega.importer module: ggml_decoder or qwen4_exp
    layers: int
    parts: tuple[tuple[int, ...], ...]  # "first-last" in the file; together they cover every layer once, in order
    host_embedding: bool  # the token embedding stays on the CPU
    host_output: bool  # the final norm and the LM head stay on the CPU
    cpu_tensors: tuple[str, ...]  # llama.cpp --override-tensor patterns (=CPU) that match the two fields above
    context: int  # KV cells; llama.cpp must run with the same -c
    prefill_sizes: tuple[int, ...]  # tokens per prefill call, largest first
    numerics: dict[str, str]  # flagmega.importer.numerics.dense_decode profile per phase
    max_chunk_mib: int  # largest weight chunk; below 1024, so that a chunk needs 1 GiB of address alignment

    @classmethod
    def load(cls, path: Path) -> "ModelSpec":
        return cls.parse(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def parse(cls, data: dict) -> "ModelSpec":
        fields = set(cls.__dataclass_fields__)
        if set(data) != fields:
            raise ValueError(f"model file: missing {sorted(fields - set(data))}, unknown {sorted(set(data) - fields)}")
        parts = []
        for text in data["parts"]:
            first, _, last = str(text).partition("-")
            parts.append(tuple(range(int(first), int(last or first) + 1)))
        spec = cls(**{**data, "parts": tuple(parts), "cpu_tensors": tuple(data["cpu_tensors"]),
                      "prefill_sizes": tuple(data["prefill_sizes"])})
        if [i for part in spec.parts for i in part] != list(range(spec.layers)):
            raise ValueError(f"model file: parts must cover layers 0-{spec.layers - 1} once, in order")
        if spec.importer not in IMPORTERS:
            raise ValueError(f"model file: importer must be one of {IMPORTERS}")
        if set(spec.numerics) != {"decode", "prefill"}:
            raise ValueError("model file: numerics needs decode and prefill")
        if list(spec.prefill_sizes) != sorted(set(spec.prefill_sizes), reverse=True):
            raise ValueError("model file: prefill_sizes must be distinct, largest first")
        spec.check_context(spec.context)
        return spec

    @staticmethod
    def check_context(context: int) -> None:
        if context <= 0 or context % 256:
            raise ValueError("the context must be a positive multiple of 256")

    def role(self, index: int) -> str | None:
        """The importer's ``part``. With the output on the CPU no part computes logits."""
        last = index == len(self.parts) - 1 and not self.host_output
        if last:
            return None if index == 0 else "suffix"
        return "prefix" if index == 0 else "middle"


def import_part(spec: ModelSpec, checkpoint, index: int, *, phase: str, tokens: int, context: int):
    from flagmega.importer import GgmlDecoderImporter, Qwen4ExpImporter

    importer = {"ggml_decoder": GgmlDecoderImporter, "qwen4_exp": Qwen4ExpImporter}[spec.importer]
    role = spec.role(index)
    return importer(
        checkpoint, layers=spec.parts[index], part=role, num_blocks=1, block_size=context, execution_phase=phase,
        num_tokens=tokens, numerics=spec.numerics[phase], host_embedding=spec.host_embedding and index == 0,
        last_logits=phase == "prefill" and role in (None, "suffix"),
    ).import_module()


def render(spec: ModelSpec, checkpoint, out: Path, *, target: str, context: int, prefill: list[int],
           force: bool, parts: list[int] | None = None) -> None:
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    options = CompileOptions(target=target, bufferize_opt_level="optimized")
    for index in range(len(spec.parts)) if parts is None else parts:
        layers = spec.parts[index]
        for name, phase, tokens in [("decode", "decode", 1), *((f"prefill{n}", "prefill", n) for n in prefill)]:
            directory = out / f"{name}-s{index}"
            weights = directory / "assets" / "rdata.bin"
            if not force and (directory / "artifact.json").is_file() and (phase == "prefill" or weights.is_file()):
                print(f"  reusing {directory.name}", flush=True)
            else:
                start = time.perf_counter()
                shutil.rmtree(directory, ignore_errors=True)
                module = import_part(spec, checkpoint, index, phase=phase, tokens=tokens, context=context)
                compiled = Compiler(options).compile(module).module
                write_artifact(compiled, directory, target=target, checkpoint=checkpoint, emit_executable=True,
                               codegen_backend="cpp", cpp_build_library=False)
                del module, compiled
                gc.collect()
                print(f"  {directory.name}: layers {layers[0]}-{layers[-1]}, {time.perf_counter() - start:.0f} s",
                      flush=True)
            if phase == "prefill":  # the part's decode weights: one copy on disk
                weights.unlink(missing_ok=True)
                os.link(out / f"decode-s{index}" / "assets" / "rdata.bin", weights)


def split_weights(spec: ModelSpec, gguf, out: Path, prefill: list[int],
                  parts: list[int] | None = None) -> tuple[list[Path], list[Path]]:
    """``(rewritten sources in program order, chunk list of each part)``."""
    from flagmega.export.ggml_hexagon import coalesce_declared, declared_names, rdata_entries
    from flagmega.export.hexagon_chunks import chunks_of, transform

    work = out / ".ggml"
    sources, chunk_files = [], []
    for index in range(len(spec.parts)) if parts is None else parts:
        decode = out / f"decode-s{index}"
        entries, _, table = rdata_entries(decode)
        named = coalesce_declared(gguf, entries, declared_names(gguf, table, decode))
        chunks, _ = chunks_of(named, max_chunk_bytes=spec.max_chunk_mib << 20)
        for name in ["decode", *(f"prefill{n}" for n in prefill)]:
            text = (out / f"{name}-s{index}" / "generated_kernels.cpp").read_text(encoding="utf-8")
            sources.append(work / f"ck-s{index}" / name / "generated_kernels.cpp")
            sources[-1].parent.mkdir(parents=True, exist_ok=True)
            # One library holds every part, so it cannot carry one part's chunk table.
            sources[-1].write_text(transform(text, chunks, emit_table=False, report_chunks=name == "decode")[0], encoding="utf-8")
        chunk_files.append(work / f"chunks-s{index}.txt")
        chunk_files[-1].write_text("".join(f"{lo} {hi}\n" for lo, hi in chunks), encoding="utf-8")
    return sources, chunk_files


def build(spec: ModelSpec, gguf_path: Path, out: Path, *, target: str, context: int | None = None,
          force: bool = False, keep_weights: bool = False) -> Path:
    """Build ``out/<library>`` and the manifests beside it; returns the library."""
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.export.ggml_hexagon import GgufFile, export_part, record_library
    from flagmega.importer import InPlaceGGUFCheckpoint

    context = context or spec.context
    spec.check_context(context)
    prefill = list(spec.prefill_sizes)
    out.mkdir(parents=True, exist_ok=True)
    library = out / spec.library
    gguf, checkpoint = GgufFile(str(gguf_path)), InPlaceGGUFCheckpoint(gguf_path)
    sources, manifests = [], []
    print(f"[1/2] Compiling {len(spec.parts)} parts x {1 + len(prefill)} programs to C++", flush=True)
    for index in range(len(spec.parts)):
        programs = [out / f"{name}-s{index}" for name in ("decode", *(f"prefill{n}" for n in prefill))]
        manifests.append(programs[0] / "assets" / "ggml" / "manifest.txt")
        done = manifests[-1].is_file() and all((p / "artifact.json").is_file() for p in programs)
        if done and not force:
            print(f"  reusing part {index}", flush=True)
        else:
            render(spec, checkpoint, out, target=target, context=context, prefill=prefill, force=force, parts=[index])
        part_sources, (chunks,) = split_weights(spec, gguf, out, prefill, parts=[index])
        sources += part_sources
        if force or not done:
            export_part(gguf, out, out, index, prefill, "llama", library_path=library, chunks_path=chunks)
        if not keep_weights:  # a copy of the part's GGUF tensors: delete it before the next part writes its own
            for program in programs:
                (program / "assets" / "rdata.bin").unlink(missing_ok=True)
    print(f"[2/2] Building {spec.library} from {len(sources)} programs", flush=True)
    shutil.rmtree(f"{library}.objects", ignore_errors=True)  # the kernel headers may have changed
    build_hexagon_program_library(sources, library, target=target)
    for manifest in manifests:
        record_library(manifest, library)
    (out / "parts.txt").write_text(
        "".join(f"{(out / f'decode-s{index}').resolve()}\n" for index in range(len(spec.parts))), encoding="utf-8")
    return library


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="model file (models/*.json)")
    parser.add_argument("--target", required=True, help="hexagon-v73 or hexagon-v81")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, help="KV cells (default: the model file's)")
    parser.add_argument("--force", action="store_true", help="render every program again")
    parser.add_argument("--keep-weights", action="store_true", help="keep the weight images after the build")
    args = parser.parse_args()
    if not args.gguf.is_file():
        parser.error(f"no such file: {args.gguf}")
    os.environ.setdefault("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", "1")  # no call may fall back to scalar loops unnoticed
    start = time.perf_counter()
    library = build(ModelSpec.load(args.model), args.gguf, args.out, target=args.target, context=args.context,
                    force=args.force, keep_weights=args.keep_weights)
    print(f"{library}: {(time.perf_counter() - start) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
