# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile a Q4_K_M model into one Hexagon v81 library for ggml-flagos and sign it (see README.md).

Run with the x64 Python of the README after `. .\\env.ps1`:  & $PY build.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROVIDER = HERE.parents[2] / "scripts" / "hexagon_provider"
sys.path[:0] = [str(HERE), str(PROVIDER)]

from build_model import ModelSpec, build
from sign import package_and_sign


def main() -> None:
    out = Path(os.environ.get("FLAGMEGA_WORK_DIR", Path.home() / "fm" / "out"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen4-35b-a3b", help="MODEL of scripts/hexagon_provider/models/MODEL-q4_k_m.json")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--ctx", type=int, help="KV capacity in tokens, a multiple of 256 (default: 33792)")
    parser.add_argument("--force", action="store_true", help="render every program again")
    args = parser.parse_args()
    if not args.gguf.is_file():
        parser.error(f"no such file: {args.gguf}")
    start = time.perf_counter()
    spec = ModelSpec.load(PROVIDER / "models" / f"{args.model}-q4_k_m.json")
    library = build(spec, args.gguf, out / spec.name, target="hexagon-v81", context=args.ctx, force=args.force)
    print("Signing", flush=True)
    stage = out / spec.name / "stage"
    package_and_sign(stage, [out / "libhexagon_buffer_runner_skel.so", library])
    print(f"Done in {(time.perf_counter() - start) / 60:.0f} min: {stage / spec.library}", flush=True)


if __name__ == "__main__":
    main()
