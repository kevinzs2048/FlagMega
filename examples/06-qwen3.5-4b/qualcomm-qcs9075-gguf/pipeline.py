# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Open a build of build.py on the board: the decode parts and every prefill set, as one HexagonPipelineBackend."""
from pathlib import Path


def sizes_of(build):
    """The prefill chunk sizes of a build, the one holding the program libraries first."""
    build = Path(build)
    sizes = sorted({int(p.name[len("prefill"):].split("-")[0]) for p in build.glob("prefill*-s0") if p.is_dir()},
                   reverse=True)
    first = [n for n in sizes if (build / f"prefill{n}-s0" / "libflagmega_programs.so").is_file()]
    return first + [n for n in sizes if n not in first]


def open_build(build, prefill=True, **kwargs):
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend
    build = Path(build).absolute()
    parts = sorted((p for p in build.glob("decode-s*") if p.is_dir()), key=lambda p: int(p.name.split("-s")[1]))
    sets = [[build / f"prefill{n}-s{i}" for i in range(len(parts))] for n in sizes_of(build)] if prefill else []
    return HexagonPipelineBackend(parts, prefill=sets, **kwargs)
