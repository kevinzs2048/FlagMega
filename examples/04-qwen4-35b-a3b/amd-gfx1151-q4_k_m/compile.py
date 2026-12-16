#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify the Qwen4-35B-A3B Q4_K_M decode artifact for amd-gfx1151."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


def run(*args) -> None:
    command = [sys.executable, "-m", "flagmega", *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the Q4_K_M GGUF checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for the verified artifact")
    parser.add_argument("--rdata-cache-dir", type=Path, help="Optional rdata cache directory")
    parser.add_argument("--checkpoint-integrity-report", type=Path, help="Optional completed SHA-256 audit")
    args = parser.parse_args()

    cmd = [
        "compile",
        "--model", args.checkpoint,
        "--full-model",
        "--mode", "decode-1",
        "--target", "amd-gfx1151",
        "--codegen-backend", "triton",
        "--emit-executable",
        "--dump-stages", "none",
        "--output", args.output,
    ]
    if args.rdata_cache_dir is not None:
        cmd.extend(["--rdata-cache-dir", args.rdata_cache_dir])
    if args.checkpoint_integrity_report is not None:
        cmd.extend(["--checkpoint-integrity-report", args.checkpoint_integrity_report])

    try:
        run(*cmd)
        run("artifact", "verify", args.output)
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
