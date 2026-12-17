# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for Example 04 Qwen4-35B-A3B Q4_K_M and INT4-gs32 on AMD gfx1151."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = (
    REPO / "examples" / "04-qwen4-35b-a3b" / "amd-gfx1151-q4_k_m",
    REPO / "examples" / "04-qwen4-35b-a3b" / "amd-gfx1151-int4-gs32",
)


@pytest.mark.parametrize("example_dir", EXAMPLES, ids=lambda p: p.name)
def test_amd_gfx1151_example_scripts_spdx_and_hygiene(example_dir: Path) -> None:
    assert (example_dir / "README.md").is_file()
    assert (example_dir / ".gitignore").is_file()
    scripts = sorted(example_dir.glob("*.py"))
    assert scripts
    forbidden = re.compile(r"/home/|/tmp/|/mnt/home-nas")
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in "\n".join(text.splitlines()[:5]), script
        assert not forbidden.search(text), f"Hardcoded machine path in {script}"
        ast.parse(text, filename=str(script))


@pytest.mark.parametrize(
    "script_rel",
    [
        "examples/04-qwen4-35b-a3b/amd-gfx1151-q4_k_m/compile.py",
        "examples/04-qwen4-35b-a3b/amd-gfx1151-q4_k_m/benchmark.py",
        "examples/04-qwen4-35b-a3b/amd-gfx1151-int4-gs32/benchmark.py",
        "examples/04-qwen4-35b-a3b/amd-gfx1151-int4-gs32/verify.py",
    ],
)
def test_amd_gfx1151_example_cli_help(script_rel: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    res = subprocess.run(
        [sys.executable, str(REPO / script_rel), "--help"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stderr
    assert "usage:" in res.stdout.lower()
