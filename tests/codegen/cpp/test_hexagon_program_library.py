# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The multi-program Hexagon library build: a direct link first; constant-extended calls and local binding
only when the library's text is past the reach of a direct call (R_HEX_B22_PCREL / R_HEX_PLT_B22_PCREL overflow)."""
import os

import pytest

from flagmega.codegen.cpp import build
from flagmega.errors import CodegenError


@pytest.fixture(autouse=True)
def tools(tmp_path, monkeypatch):
    """A Hexagon Tools directory whose compiler exists; _run_build is replaced, so nothing runs it."""
    for name in [name for name in os.environ if name.startswith(("FLAGMEGA_HEXAGON_", "HEXAGON_", "HEXKL_"))]:
        monkeypatch.delenv(name)
    compiler = tmp_path / "tools" / "bin" / ("hexagon-clang++.exe" if os.name == "nt" else "hexagon-clang++")
    compiler.parent.mkdir(parents=True)
    compiler.write_text("")
    monkeypatch.setenv("HEXAGON_TOOLS_ROOT", str(tmp_path / "tools"))


def _sources(tmp_path):
    sources = []
    for i in range(2):
        source = tmp_path / f"p{i}.cpp"
        source.write_text("// program\n")
        sources.append(source)
    return sources


def _record(monkeypatch, fail_link_with=None):
    commands = []

    def run(command, toolchain):
        commands.append(command)
        links = [c for c in commands if "-shared" in c]
        if "-shared" in command and fail_link_with and len(links) == 1:
            raise CodegenError(f"Building the Hexagon program library failed (hexagon-v73, exit 1).\n{fail_link_with}")

    monkeypatch.setattr(build, "_run_build", run)
    return commands


def test_direct_link_keeps_the_default_flags(tmp_path, monkeypatch):
    commands = _record(monkeypatch)
    build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so", target="hexagon-v73")
    assert sum("-shared" in c for c in commands) == 1
    assert not any("-mlong-calls" in c or "-Wl,-Bsymbolic" in c for c in commands)


@pytest.mark.parametrize("relocation", ["R_HEX_B22_PCREL", "R_HEX_PLT_B22_PCREL"])  # a call, or a libgcc call via the PLT
def test_call_overflow_rebuilds_with_long_calls(tmp_path, monkeypatch, relocation):
    commands = _record(monkeypatch, f"Error: Relocation overflow when applying relocation `{relocation}' for symbol")
    build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so", target="hexagon-v73")
    links = [c for c in commands if "-shared" in c]
    assert len(links) == 2 and "-Wl,-Bsymbolic" in links[1] and "-Wl,-Bsymbolic" not in links[0]
    compiles = [c for c in commands if "-c" in c]
    assert len(compiles) == 6  # 2 programs + dispatcher, twice
    assert all("-mlong-calls" in c for c in compiles[3:]) and not any("-mlong-calls" in c for c in compiles[:3])


def test_other_link_errors_propagate(tmp_path, monkeypatch):
    _record(monkeypatch, "Error: undefined symbol: foo")
    with pytest.raises(CodegenError, match="undefined symbol"):
        build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so", target="hexagon-v73")


@pytest.mark.parametrize("arch", ["v73", "v81"])
def test_the_target_selects_the_architecture(tmp_path, monkeypatch, arch):
    commands = _record(monkeypatch)
    build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so", target=f"hexagon-{arch}")
    assert all(f"-m{arch}" in c for c in commands)


def test_v81_defaults_and_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HEXAGON_SDK_ROOT", str(tmp_path / "sdk"))
    flags = build.resolve_toolchain("hexagon-v81").target_flags
    assert {"-DFTT_HEXAGON_NATIVE_HMX=1", "-DFTT_HEXAGON_W8A8_HMX=1", "-DFTT_POOL_PARTS=8"} <= set(flags)
    assert not any(flag.startswith(("-DFTT_HEXAGON_NATIVE_HMX", "-DFTT_POOL_PARTS", "-DFTT_HEXAGON_W8A8"))
                   for flag in build.resolve_toolchain("hexagon-v73").target_flags)
    monkeypatch.setenv("FLAGMEGA_HEXAGON_POOL_PARTS", "6")
    assert "-DFTT_POOL_PARTS=6" in build.resolve_toolchain("hexagon-v81").target_flags


def test_v81_refuses_prefill_without_int8_projections(tmp_path, monkeypatch):
    monkeypatch.setenv("HEXAGON_SDK_ROOT", str(tmp_path / "sdk"))
    monkeypatch.setenv("FLAGMEGA_HEXAGON_W8A8_HMX", "0")
    build.resolve_toolchain("hexagon-v73")
    with pytest.raises(CodegenError, match="NaN"):
        build.resolve_toolchain("hexagon-v81")


def test_the_old_architecture_variable_cannot_contradict_the_target(monkeypatch):
    monkeypatch.setenv("FLAGMEGA_HEXAGON_ARCH", "v81")
    build.resolve_toolchain("hexagon-v81")
    with pytest.raises(CodegenError, match="compile for the target hexagon-v81"):
        build.resolve_toolchain("hexagon-v73")


def test_extra_objects_and_defines_survive_the_long_call_build(tmp_path, monkeypatch):
    commands = _record(monkeypatch)
    monkeypatch.setenv("FLAGMEGA_HEXAGON_LONG_CALLS", "1")
    build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so", target="hexagon-v73",
                                        defines=("SOME_DEFINE",), extra_objects=("extra.o",))
    assert sum("-DSOME_DEFINE" in c for c in commands) == 2
    assert "extra.o" in next(c for c in commands if "-shared" in c)
