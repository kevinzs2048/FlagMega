"""The multi-program Hexagon library build: a direct link first; constant-extended calls and local binding
only when the library's text is past the reach of a direct call (R_HEX_B22_PCREL / R_HEX_PLT_B22_PCREL overflow)."""
import pytest

from flagmega.codegen.cpp import build
from flagmega.errors import CodegenError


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
    build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so")
    assert sum("-shared" in c for c in commands) == 1
    assert not any("-mlong-calls" in c or "-Wl,-Bsymbolic" in c for c in commands)


@pytest.mark.parametrize("relocation", ["R_HEX_B22_PCREL", "R_HEX_PLT_B22_PCREL"])  # a call, or a libgcc call via the PLT
def test_call_overflow_rebuilds_with_long_calls(tmp_path, monkeypatch, relocation):
    commands = _record(monkeypatch, f"Error: Relocation overflow when applying relocation `{relocation}' for symbol")
    build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so")
    links = [c for c in commands if "-shared" in c]
    assert len(links) == 2 and "-Wl,-Bsymbolic" in links[1] and "-Wl,-Bsymbolic" not in links[0]
    compiles = [c for c in commands if "-c" in c]
    assert len(compiles) == 6  # 2 programs + dispatcher, twice
    assert all("-mlong-calls" in c for c in compiles[3:]) and not any("-mlong-calls" in c for c in compiles[:3])


def test_other_link_errors_propagate(tmp_path, monkeypatch):
    _record(monkeypatch, "Error: undefined symbol: foo")
    with pytest.raises(CodegenError, match="undefined symbol"):
        build.build_hexagon_program_library(_sources(tmp_path), tmp_path / "lib.so")
