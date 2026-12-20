# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile a generated C++ package into a loadable shared library.

A Triton package needs no build step: the runtime JIT-compiles the generated
Python at prepare time. A C++ package does, and the compiler is the backend
vendor's, so the toolchain facts live per architecture here rather than in the
renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import os
import shutil
import subprocess

from flagmega.errors import CodegenError


FTT_INCLUDE_DIR = Path(__file__).parent / "ftt" / "include"


def validate_cpp_max_registers(
    value: int | None, *, target: str, codegen_backend: str = "cpp",
    emit_executable: bool = True,
) -> None:
    """Reject unsupported resource requests before compilation or output writes."""
    if value is None:
        return
    if type(value) is not int or not 1 <= value <= 255:
        raise CodegenError("cpp_max_registers must be an integer between 1 and 255.")
    if (codegen_backend != "cpp" or not emit_executable
            or str(target) not in {"nvidia-sm89", "nvidia-sm90", "nvidia-sm120"}):
        raise CodegenError(
            "cpp_max_registers requires an executable NVIDIA C++ artifact."
        )


@dataclass(frozen=True)
class CppToolchain:
    """One backend's device-C++ compiler invocation."""

    name: str
    compiler: Path
    # Flags that select the device target. Separate from the generic flags so
    # a second architecture only supplies these.
    target_flags: tuple[str, ...]
    link_flags: tuple[str, ...]
    # Preprocessor definition that selects the FTT arch headers.
    arch_define: str
    host_flags: tuple[str, ...] = ("-fPIC",)

    def command(
        self, source: Path, output: Path, *, max_registers_per_thread: int | None = None,
    ) -> tuple[str, ...]:
        validate_cpp_max_registers(max_registers_per_thread, target=self.name)
        resource_flags = (() if max_registers_per_thread is None else
                          (f"--maxrregcount={max_registers_per_thread}",))
        return (
            str(self.compiler),
            *self.target_flags,
            "-std=c++20",
            "-O3",
            *resource_flags,
            *self.host_flags,
            "-shared",
            f"-D{self.arch_define}",
            f"-I{FTT_INCLUDE_DIR}",
            str(source),
            "-o",
            str(output),
            *self.link_flags,
        )


def _corex_root() -> Path:
    """Resolve the COREX installation the device compiler lives in."""

    override = os.environ.get("COREX_HOME")
    if override:
        return Path(override)
    return Path("/usr/local/corex")


def iluvatar_bi_v150_toolchain() -> CppToolchain:
    root = _corex_root()
    return CppToolchain(
        name="iluvatar-bi-v150",
        compiler=root / "bin" / "clang++",
        # `-x ivcore` selects COREX's device-C++ driver mode; ivcore11 is the
        # BI-V150's device architecture. Extra load latency lets the vendor
        # scheduler move packed BF16 loads ahead of dependent dot instructions,
        # including its pass after register allocation. Measured together on
        # the full decode package; neither flag changes arithmetic ordering.
        target_flags=("-x", "ivcore", "--cuda-gpu-arch=ivcore11",
                      "-mllvm", "-iluvatar-extra-load-latency=80",
                      "-mllvm", "-iluvatar-extra-latency-post-ra=40"),
        link_flags=(f"-L{root / 'lib64'}", "-lcudart"),
        arch_define="FTT_ARCH_ILUVATAR",
    )


@dataclass(frozen=True)
class HexagonBuildDefaults:
    """Kernel configuration of one cDSP architecture. Each field has an environment override."""

    # The in-tree HMX instructions instead of the HexKL add-on (FLAGMEGA_HEXAGON_NATIVE_HMX).
    native_hmx: bool = False
    # INT8 matrix-unit projections (FLAGMEGA_HEXAGON_W8A8_HMX).
    w8a8_hmx: bool = False
    # HVX worker count; None keeps the header's default (FLAGMEGA_HEXAGON_POOL_PARTS).
    pool_parts: int | None = None


_HEXAGON_BUILD_DEFAULTS = {
    "v73": HexagonBuildDefaults(),
    "v81": HexagonBuildDefaults(native_hmx=True, w8a8_hmx=True, pool_parts=8),
}


def _hexagon_flag(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0") == "1"


def hexagon_toolchain(target: str) -> CppToolchain:
    """Qualcomm Hexagon SDK clang (HEXAGON_TOOLS_ROOT = .../HEXAGON_Tools/<version>/Tools)."""

    arch = str(target).removeprefix("hexagon-")
    if arch not in _HEXAGON_BUILD_DEFAULTS:
        raise CodegenError(f"Unknown Hexagon target {target!r}; known: "
                           f"{sorted('hexagon-' + name for name in _HEXAGON_BUILD_DEFAULTS)}.")
    if os.environ.get("FLAGMEGA_HEXAGON_ARCH", arch) != arch:
        raise CodegenError(f"FLAGMEGA_HEXAGON_ARCH={os.environ['FLAGMEGA_HEXAGON_ARCH']} no longer selects the "
                           f"architecture: compile for the target hexagon-{os.environ['FLAGMEGA_HEXAGON_ARCH']}.")
    defaults = _HEXAGON_BUILD_DEFAULTS[arch]
    root = Path(os.environ.get("HEXAGON_TOOLS_ROOT", "/opt/hexagon/Tools"))
    compiler_name = "hexagon-clang++.exe" if os.name == "nt" else "hexagon-clang++"
    compiler = root / "bin" / compiler_name
    if not compiler.is_file():
        compiler = root / "bin" / "hexagon-clang++"
    target_flags = (f"-m{arch}", "-mhvx", "-mhvx-length=128B", "-mhvx-ieee-fp", "-G0")
    link_flags: tuple[str, ...] = ()
    sdk = os.environ.get("HEXAGON_SDK_ROOT")
    if sdk:
        # A DSP-loadable library for the FastRPC runtime: the SDK's HAP headers,
        # no host start files, and the target's PIC libc/libgcc (as SDK skels).
        pic = root / "target" / "hexagon" / "lib" / arch / "G0" / "pic"
        target_flags += ("-DFTT_HEXAGON_FASTRPC", f"-I{Path(sdk) / 'incs'}", f"-I{Path(sdk) / 'incs' / 'stddef'}",
                         f"-I{Path(sdk) / 'rtos' / 'qurt' / f'compute{arch}' / 'include' / 'qurt'}",
                         "-fno-exceptions", "-fno-rtti")
        if os.name == "nt":
            # Avoid embedding Windows host paths in DT_NEEDED; the DSP shell provides libc/libm.
            link_flags = ("-nostdlib", str(pic / "libgcc.a"))
        else:
            link_flags = ("-nostdlib", str(pic / "libgcc.a"), "-Wl,--no-as-needed", str(pic / "libc.so"))
        hexkl = os.environ.get("HEXKL_ROOT")
        if hexkl:
            # HMX (prefill) kernels through the QTI HexKL micro API: headers and
            # the static library of the add-on, located by HEXKL_ROOT (not part
            # of this tree). Without it the fp16_hmx calls take their scalar path.
            target_flags += ("-mhmx", "-Drestrict=__restrict", f"-I{Path(hexkl) / 'include'}")
            link_flags = (str(Path(hexkl) / "lib" / f"hexagon_toolv19_{arch}" / "libhexkl_micro.a"), *link_flags)
        elif _hexagon_flag("FLAGMEGA_HEXAGON_NATIVE_HMX", defaults.native_hmx):
            target_flags += ("-mhmx", "-DFTT_HEXAGON_NATIVE_HMX=1", "-Drestrict=__restrict")
        pool_parts = os.environ.get("FLAGMEGA_HEXAGON_POOL_PARTS") or defaults.pool_parts
        if pool_parts:
            target_flags += (f"-DFTT_POOL_PARTS={int(pool_parts)}",)
        if _hexagon_flag("FLAGMEGA_HEXAGON_Q4K_VRMPY", False):
            target_flags += ("-DFTT_HEXAGON_Q4K_VRMPY=1",)
        if _hexagon_flag("FLAGMEGA_HEXAGON_W8A8_HMX", defaults.w8a8_hmx):
            target_flags += ("-DFTT_HEXAGON_W8A8_HMX=1",)
        elif defaults.w8a8_hmx:
            raise CodegenError(f"FLAGMEGA_HEXAGON_W8A8_HMX=0 is not supported on hexagon-{arch}: its prefill kernels "
                               "without INT8 activations return NaN.")
        if os.environ.get("FLAGMEGA_HEXAGON_KV_CELL_MAJOR") == "1":
            target_flags += ("-DFTT_KV_CELL_MAJOR=1", "-DFTT_HEXAGON_KV_TOKEN_MAJOR=1")
        elif os.environ.get("FLAGMEGA_HEXAGON_KV_TOKEN_MAJOR") == "1":
            target_flags += ("-DFTT_HEXAGON_KV_TOKEN_MAJOR=1",)
        if os.environ.get("FLAGMEGA_HEXAGON_KERNEL_PROFILE") == "1":
            target_flags += ("-DFTT_KERNEL_PROFILE=1",)
    return CppToolchain(
        name=f"hexagon-{arch}",
        compiler=compiler,
        target_flags=target_flags,
        link_flags=link_flags,
        arch_define="FTT_ARCH_HEXAGON",
    )


_TOOLCHAINS = {
    "iluvatar-bi-v150": iluvatar_bi_v150_toolchain,
}


def nvidia_toolchain(target: str) -> CppToolchain:
    """NVCC's driver syntax differs from the COREX clang driver."""
    root = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda")
    compiler = root / "bin" / "nvcc"
    if not compiler.is_file() and not (os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")):
        found = shutil.which("nvcc")
        if found:
            compiler = Path(found)
    return CppToolchain(
        name=target,
        compiler=compiler,
        target_flags=("-x", "cu", f"-arch=sm_{target.removeprefix('nvidia-sm')}"),
        link_flags=(),  # NVCC supplies cudart and its installation's library path.
        arch_define="FTT_ARCH_NVIDIA",
        host_flags=("-Xcompiler", "-fPIC"),
    )


for _target in ("nvidia-sm89", "nvidia-sm90", "nvidia-sm120"):
    _TOOLCHAINS[_target] = lambda target=_target: nvidia_toolchain(target)


for _arch in _HEXAGON_BUILD_DEFAULTS:
    _TOOLCHAINS[f"hexagon-{_arch}"] = lambda target=f"hexagon-{_arch}": hexagon_toolchain(target)


def resolve_toolchain(target: str) -> CppToolchain:
    try:
        factory = _TOOLCHAINS[str(target)]
    except KeyError as error:
        raise CodegenError(
            f"The C++ backend has no device toolchain for target {target!r}; "
            f"known targets: {sorted(_TOOLCHAINS)}."
        ) from error
    toolchain = factory()
    if not toolchain.compiler.is_file():
        raise CodegenError(
            f"C++ backend device compiler {toolchain.compiler} is missing. Set "
            "CUDA_HOME/CUDA_PATH for NVIDIA, COREX_HOME for Iluvatar or "
            "HEXAGON_TOOLS_ROOT for Hexagon if "
            "the toolchain is installed elsewhere."
        )
    return toolchain


def build_cpp_package(
    source: str | Path,
    output: str | Path,
    *,
    target: str,
    max_registers_per_thread: int | None = None,
    build_provenance: dict[str, object] | None = None,
) -> Path:
    """Compile one generated source into a shared library and return its path."""

    validate_cpp_max_registers(max_registers_per_thread, target=target)
    toolchain = resolve_toolchain(target)
    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    if not source_path.is_file():
        raise CodegenError(f"Generated C++ source {source_path} is missing.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = toolchain.command(
        source_path, output_path, max_registers_per_thread=max_registers_per_thread)
    if build_provenance is not None:
        version = subprocess.run(
            [str(toolchain.compiler), "--version"], capture_output=True, text=True, check=False)
        if version.returncode != 0:
            raise CodegenError(f"Cannot identify C++ compiler {toolchain.compiler}: {version.stderr.strip()}")
        build_provenance.update(
            argv=list(command), compiler={
                "path": str(toolchain.compiler), "realpath": str(toolchain.compiler.resolve()),
                "sha256": hashlib.sha256(toolchain.compiler.read_bytes()).hexdigest(),
                "version": version.stdout.strip(),
            }, started_UTC=datetime.now(timezone.utc).isoformat())
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_provenance is not None:
        build_provenance.update(
            actual_exit_code=result.returncode,
            stdout=result.stdout, stderr=result.stderr,
            completed_UTC=datetime.now(timezone.utc).isoformat())
    if result.returncode != 0:
        raise CodegenError(
            f"Building the generated C++ package failed ({toolchain.name}, exit "
            f"{result.returncode}).\nCommand: {' '.join(command)}\n"
            f"{result.stderr.strip()}"
        )
    if not output_path.is_file():
        raise CodegenError(
            f"The C++ package build reported success but produced no "
            f"{output_path}."
        )
    return output_path


# The external symbols of one generated Hexagon program (call_graph template).
_HEXAGON_PROGRAM_SYMBOLS = ("hexagon_forward_buffers", "main", "flagmega_launch", "flagmega_main",
                            "flagmega_abi_version", "flagmega_argument_count", "_ftt_grid_barrier_counters")

_HEXAGON_DISPATCH = """// Generated: the FastRPC entry of a multi-program FlagMega DSP library. The
// program is the reserved u32 of the request's first argument descriptor
// (bytes 8..11; single-program libraries ignore it).
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(FTT_HEXAGON_FASTRPC)
#include "HAP_mem.h"
#endif
{window_include}extern "C" {{
{declarations}
// Launch flags (high 16 bits of the program word; bit 0: skip the next-token head).
int ftt_hexagon_launch_flags = 0;
// Chain flags during 0xC4A1C4A1 chained dispatch: bit 0 = not first segment, bit 1 = not last segment.
int ftt_hexagon_chain_flags = 0;
// Active delayed-mmap rdata region tag (fd) and base VA so dynamic HAP_mmap VAs never alias or miss weight caches.
unsigned int ftt_hexagon_panel_tag = 0;
uintptr_t ftt_hexagon_panel_base = 0;
struct ftt_hexagon_panel_region {{
    uintptr_t base;
    uintptr_t end;
    unsigned int tag;
}};
ftt_hexagon_panel_region ftt_hexagon_panel_regions[16] = {{}};
unsigned int ftt_hexagon_panel_region_count = 0;
// Optional device-side W8A8 pre-packed weight arena slabs registered via program 0xFFFE / released via 0xFFFF.
// launch_flags == 0: permanently mapped slab; launch_flags == (prog + 1): per-program delayed HAP_mmap slab
// mapped only while `prog` executes so multi-part 1-session models can hold their whole packed W8A8 weights.
struct ftt_w8a8_arena_slab {{
    int fd;
    unsigned char *base;
    size_t capacity;
    size_t used;
    bool delayed;
    int bound_program;  // -1 = global permanent, >= 0 = delayed HAP_mmap bound to bound_mask programs
    unsigned long long bound_mask[2];
}};
static ftt_w8a8_arena_slab g_w8a8_arenas[32] = {{}};
static unsigned int g_w8a8_arena_count = 0;
static int g_w8a8_active_program = -1;
unsigned int ftt_hexagon_w8a8_arena_epoch = 0;
static inline bool ftt_w8a8_matches(const ftt_w8a8_arena_slab &s, int prog) {{
    if (s.bound_program < 0) return true;
    if (prog < 0) return false;
    if (prog < 128) return ((s.bound_mask[prog >> 6] >> (prog & 63)) & 1ull) != 0;
    return s.bound_program == prog;
}}
static inline void ftt_w8a8_ensure_mapped(unsigned int i) {{
#if defined(FTT_HEXAGON_FASTRPC)
    if (i < g_w8a8_arena_count && g_w8a8_arenas[i].base == nullptr
        && g_w8a8_arenas[i].bound_program >= 0 && ftt_w8a8_matches(g_w8a8_arenas[i], g_w8a8_active_program)) {{
        void *b = HAP_mmap(nullptr, static_cast<int>(g_w8a8_arenas[i].capacity), HAP_PROT_READ | HAP_PROT_WRITE, 0,
                           g_w8a8_arenas[i].fd, 0);
        if (b != nullptr && b != reinterpret_cast<void *>(-1)) {{
            g_w8a8_arenas[i].base = static_cast<unsigned char *>(b);
        }}
    }}
#else
    (void)i;
#endif
}}
unsigned char *ftt_hexagon_w8a8_slab_base(unsigned int slab_idx) {{
    ftt_w8a8_ensure_mapped(slab_idx);
    return (slab_idx < g_w8a8_arena_count) ? g_w8a8_arenas[slab_idx].base : nullptr;
}}
unsigned char *ftt_hexagon_w8a8_arena_alloc_off(size_t bytes, size_t align, unsigned int *slab_out, size_t *off_out) {{
    if (align < 256) align = 256;
    for (unsigned int i = 0; i < g_w8a8_arena_count; ++i) {{
        if (!ftt_w8a8_matches(g_w8a8_arenas[i], g_w8a8_active_program)) continue;
        ftt_w8a8_ensure_mapped(i);
        if (!g_w8a8_arenas[i].base) continue;
        size_t pos = (g_w8a8_arenas[i].used + align - 1) & ~(align - 1);
        if (pos + bytes <= g_w8a8_arenas[i].capacity) {{
            g_w8a8_arenas[i].used = pos + bytes;
            if (slab_out) *slab_out = i;
            if (off_out) *off_out = pos;
            return g_w8a8_arenas[i].base + pos;
        }}
    }}
    return nullptr;
}}
unsigned char *ftt_hexagon_w8a8_arena_alloc(size_t bytes, size_t align) {{
    return ftt_hexagon_w8a8_arena_alloc_off(bytes, align, nullptr, nullptr);
}}
static int ftt_w8a8_arena_ctrl(unsigned program, const unsigned char *in, int in_len, unsigned char *out,
                               int out_len, unsigned long long *us) {{
    if (out_len < 16) return 90;
    int status = 0;
#if defined(FTT_HEXAGON_FASTRPC)
    if (program == 0xFFFEu) {{
        unsigned int count = 0;
        if (in_len >= 4) memcpy(&count, in, 4);
        const int bound_prog = (ftt_hexagon_launch_flags > 0) ? (ftt_hexagon_launch_flags - 1) : -1;
        if (count < 1 || in_len < int(4 + 16 * count)) {{ status = 91; }}
        else {{
            for (unsigned int i = 0; i < count && status == 0; ++i) {{
                int fd = -1;
                unsigned long long cap = 0;
                memcpy(&fd, in + 4 + 16 * i, 4);
                memcpy(&cap, in + 12 + 16 * i, 8);
                if (fd < 0 || cap == 0 || g_w8a8_arena_count >= 32u) {{ status = 91; break; }}
                if (bound_prog >= 0) {{
                    // If this fd is already registered as a delayed slab, share it across additional programs (e.g. pf512 + pf1024).
                    bool merged = false;
                    for (unsigned int j = 0; j < g_w8a8_arena_count; ++j) {{
                        if (g_w8a8_arenas[j].fd == fd && g_w8a8_arenas[j].bound_program >= 0) {{
                            if (bound_prog < 128) g_w8a8_arenas[j].bound_mask[bound_prog >> 6] |= (1ull << (bound_prog & 63));
                            merged = true;
                            break;
                        }}
                    }}
                    if (merged) continue;
                    // Delayed per-program slab: verify HAP_mmap succeeds once, then unmap until bound_prog runs.
                    void *probe = HAP_mmap(nullptr, static_cast<int>(cap), HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
                    if (probe == nullptr || probe == reinterpret_cast<void *>(-1)) {{ status = 92; break; }}
                    HAP_munmap(probe, static_cast<int>(cap));
                    ftt_w8a8_arena_slab ns = {{fd, nullptr, size_t(cap), 0, true, bound_prog, {{0ull, 0ull}}}};
                    if (bound_prog < 128) ns.bound_mask[bound_prog >> 6] |= (1ull << (bound_prog & 63));
                    g_w8a8_arenas[g_w8a8_arena_count++] = ns;
                }} else {{
                    void *base = nullptr;
                    uint64 phys = 0;
                    bool delayed = false;
                    if (HAP_mmap_get(fd, &base, &phys) != 0 || base == nullptr) {{
                        base = HAP_mmap(nullptr, static_cast<int>(cap), HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
                        if (base == nullptr || base == reinterpret_cast<void *>(-1)) {{ status = 92; break; }}
                        delayed = true;
                    }}
                    g_w8a8_arenas[g_w8a8_arena_count++] = {{fd, static_cast<unsigned char *>(base), size_t(cap), 0, delayed, -1, {{0ull, 0ull}}}};
                }}
            }}
        }}
    }} else if (program == 0xFFFFu) {{
        for (unsigned int i = 0; i < g_w8a8_arena_count; ++i) {{
            if (g_w8a8_arenas[i].delayed && g_w8a8_arenas[i].base)
                HAP_munmap(g_w8a8_arenas[i].base, static_cast<int>(g_w8a8_arenas[i].capacity));
            else if (!g_w8a8_arenas[i].delayed && g_w8a8_arenas[i].fd >= 0)
                HAP_mmap_put(g_w8a8_arenas[i].fd);
            g_w8a8_arenas[i] = {{-1, nullptr, 0, 0, false, -1, {{0ull, 0ull}}}};
        }}
        g_w8a8_arena_count = 0;
        ++ftt_hexagon_w8a8_arena_epoch;
    }}
#else
    (void)program; (void)in; (void)in_len;
    status = 96;
#endif
    const unsigned int zero = 0;
    const unsigned long long z64 = 0;
    memcpy(out, &status, 4);
    memcpy(out + 4, &zero, 4);
    memcpy(out + 8, &z64, 8);
    if (us) *us = 0;
    return 0;
}}
int main(int argc, char **argv) {{ (void)argc; (void)argv; return 0; }}
static int ftt_dispatch_one(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                            unsigned long long *us);
// Kernel profiling builds (FTT_KERNEL_PROFILE) define this table; a reply longer than 16 bytes carries it.
__attribute__((weak)) unsigned long long ftt_kernel_profile[1024];
static void ftt_profile_reply(unsigned char *out, int out_len) {{
    if (out_len < 16 + int(sizeof(ftt_kernel_profile))) return;
    memcpy(out + 16, ftt_kernel_profile, sizeof(ftt_kernel_profile));
    memset(ftt_kernel_profile, 0, sizeof(ftt_kernel_profile));
}}
// A chained request runs several programs of this library in one call, in order: u32 magic 0xC4A1C4A1, u32
// segments, then per segment u32 program word, u32 argument count and its argument descriptors. The reply is
// the first failing segment's (or the last one's) with the summed entry microseconds.
int hexagon_forward_buffers(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                            unsigned long long *us) {{
    unsigned magic = 0;
    if (in_len >= 8) memcpy(&magic, in, 4);
{window_release}    if (magic != 0xC4A1C4A1u) return ftt_dispatch_one(in, in_len, out, out_len, us);
    unsigned segments = 0;
    memcpy(&segments, in + 4, 4);
    int at = 8;
    unsigned long long total = 0;
    static unsigned char request[4 + 64 * 16];
{window_chain}    for (unsigned segment = 0; segment < segments; ++segment) {{
        unsigned word = 0, count = 0;
        if (at + 8 > in_len) return 97;
        memcpy(&word, in + at, 4);
        memcpy(&count, in + at + 4, 4);
        at += 8;
        if (count == 0 || count > 64 || at + int(16 * count) > in_len) return 98;
        memcpy(request, &count, 4);
        memcpy(request + 4, in + at, 16 * count);
        memcpy(request + 8, &word, 4);  // the program word in the first descriptor's reserved u32
        at += int(16 * count);
        unsigned long long segment_us = 0;
        ftt_hexagon_chain_flags = (segment > 0 ? 1 : 0) | (segment + 1 < segments ? 2 : 0);
{window_enter}        const int rc = ftt_dispatch_one(request, int(4 + 16 * count), out, out_len, &segment_us);
        ftt_hexagon_chain_flags = 0;
        total += segment_us;
        int status = 0;
        memcpy(&status, out, 4);
        if (rc || status) {{ *us = total; return rc; }}
    }}
    memcpy(out + 8, &total, 8);
    *us = total;
    ftt_profile_reply(out, out_len);
    return 0;
}}
static int ftt_dispatch_one(const unsigned char *in, int in_len, unsigned char *out, int out_len,
                            unsigned long long *us) {{
    unsigned program = 0;
    if (in_len >= 12) memcpy(&program, in + 8, 4);
    ftt_hexagon_launch_flags = int(program >> 16);
    program &= 0xffffu;
    if (program == 0xFFFEu || program == 0xFFFFu) return ftt_w8a8_arena_ctrl(program, in, in_len, out, out_len, us);
    g_w8a8_active_program = int(program);
    int rc = 96;
    switch (program) {{
{cases}
    default: rc = 96; break;
    }}
#if defined(FTT_HEXAGON_FASTRPC)
    for (unsigned int i = 0; i < g_w8a8_arena_count; ++i) {{
        if (g_w8a8_arenas[i].bound_program >= 0 && ftt_w8a8_matches(g_w8a8_arenas[i], int(program)) && g_w8a8_arenas[i].base != nullptr) {{
            HAP_munmap(g_w8a8_arenas[i].base, static_cast<int>(g_w8a8_arenas[i].capacity));
            g_w8a8_arenas[i].base = nullptr;
        }}
    }}
#endif
    g_w8a8_active_program = -1;
    return rc;
}}
}}
"""

# The chained request's sliding window of weight mappings (ftt/arch/hexagon/map_window.h), in a library with programs
# that report the weight chunks they are done with: the programs' own mapping calls are wrapped to take the window's.
_HEXAGON_MAP_CALLS = ("HAP_mmap", "HAP_munmap", "HAP_mmap_get", "HAP_mmap_put")
_HEXAGON_MAP_WINDOW = {
    "window_include": """#include <ftt/arch/hexagon/map_window.h>
// Programs that report their weight chunks.
static const bool ftt_reports_chunks[] = {@};
static bool ftt_reports(const unsigned char *in, int in_len) {
    unsigned program = ~0u;
    if (in_len >= 12) memcpy(&program, in + 8, 4);
    program &= 0xffffu;
    return program < sizeof(ftt_reports_chunks) / sizeof(ftt_reports_chunks[0]) && ftt_reports_chunks[program];
}
""",
    "window_release": "    if (magic != 0xC4A1C4A1u) ftt_window_release();\n",
    "window_chain": "    ftt_window_chain window(in, in_len, segments, ftt_reports(in, in_len));\n",
    "window_enter": "        window.enter(segment);\n",
}


def build_hexagon_program_library(sources, output: str | Path, *, target: str, defines=(), extra_objects=()) -> Path:
    """Link several generated sources of one Hexagon ``target`` into one DSP library.

    Program i keeps its kernels and its entry renamed to ``<symbol>__program<i>``;
    a generated dispatcher is the library's ``hexagon_forward_buffers``. The
    programs share the library's Hexagon runtime state (one weight-layout
    ownership table, worker pool and HMX lease), so they may run on one rdata
    buffer: a decode and a prefill program of the same layers.

    ``defines``: extra preprocessor names for every program (e.g. the op
    library's FTT_HEXAGON_OPLIB_STAGE_WEIGHTS); ``extra_objects``: more objects
    linked into the library (the op library's expf); none by default."""

    toolchain = resolve_toolchain(target)
    sources = [Path(source).resolve() for source in sources]
    output = Path(output).resolve()
    if len(sources) < 2:
        raise CodegenError("A multi-program library needs at least two programs.")
    work = output.parent / (output.name + ".objects")
    work.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if not source.is_file():
            raise CodegenError(f"Generated C++ source {source} is missing.")
    # Libraries of this many programs pass the 8 MiB reach of a direct call (below); skip the attempt without long calls.
    use_long_calls = os.environ.get("FLAGMEGA_HEXAGON_LONG_CALLS") == "1" or len(sources) >= 12
    if use_long_calls:
        return _link_hexagon_programs(toolchain, sources, output, work, ("-mlong-calls",), ("-Wl,-Bsymbolic",),
                                      defines=defines, extra_objects=extra_objects)
    try:
        return _link_hexagon_programs(toolchain, sources, output, work, (), defines=defines,
                                      extra_objects=extra_objects)
    except CodegenError as error:
        # Past +-8 MiB of text (mixed K-quant weights: two forms of each layer per program) a
        # direct call cannot reach every function: rebuild with constant-extended calls, and bind
        # the library's own symbols locally (the prebuilt HexKL code otherwise calls through PLT
        # entries at the start of the image).
        if "Relocation overflow" not in str(error) or "B22_PCREL" not in str(error):  # R_HEX_B22_PCREL, R_HEX_PLT_B22_PCREL
            raise
    return _link_hexagon_programs(toolchain, sources, output, work, ("-mlong-calls",), ("-Wl,-Bsymbolic",),
                                  defines=defines, extra_objects=extra_objects)


def _link_hexagon_programs(toolchain, sources, output, work, extra_flags, extra_link_flags=(), defines=(),
                           extra_objects=()) -> Path:
    from concurrent.futures import ThreadPoolExecutor
    objects, declarations, cases, commands = [], [], [], []
    for index, source in enumerate(sources):
        obj = work / f"program{index}.o"
        renames = tuple(f"-D{symbol}={symbol}__program{index}" for symbol in _HEXAGON_PROGRAM_SYMBOLS)
        command = (str(toolchain.compiler), *toolchain.target_flags, *extra_flags, "-std=c++20", "-O3",
                   *toolchain.host_flags, *renames, *(f"-D{name}" for name in defines), f"-D{toolchain.arch_define}",
                   f"-I{FTT_INCLUDE_DIR}", "-c",
                   str(source), "-o", str(obj))
        commands.append(command)
        objects.append(str(obj))
        declarations.append(f"int hexagon_forward_buffers__program{index}(const unsigned char *, int, unsigned char *,"
                            f" int, unsigned long long *);")
        cases.append(f"    case {index}: rc = hexagon_forward_buffers__program{index}(in, in_len, out, out_len, us); break;")
    dispatch = work / "dispatch.cpp"
    reports = ["ftt_hexagon_chunk_done(" in source.read_text(encoding="utf-8") for source in sources]
    window = {name: text if any(reports) else "" for name, text in _HEXAGON_MAP_WINDOW.items()}
    window["window_include"] = window["window_include"].replace("@", ", ".join("true" if r else "false" for r in reports))
    if any(reports):
        extra_link_flags = (*extra_link_flags, *(f"-Wl,--wrap={name}" for name in _HEXAGON_MAP_CALLS))
    dispatch.write_text(_HEXAGON_DISPATCH.format(declarations="\n".join(declarations), cases="\n".join(cases), **window))
    dispatch_object = work / "dispatch.o"
    commands.append((str(toolchain.compiler), *toolchain.target_flags, *extra_flags, "-std=c++20", "-O2",
                     *toolchain.host_flags, f"-I{FTT_INCLUDE_DIR}", "-c", str(dispatch), "-o", str(dispatch_object)))
    max_jobs = int(os.environ.get("FLAGMEGA_HEXAGON_BUILD_JOBS", str(min(os.cpu_count() or 4, 10))))
    with ThreadPoolExecutor(max_workers=max(1, min(len(commands), max_jobs))) as pool:
        for future in [pool.submit(_run_build, cmd, toolchain) for cmd in commands]:
            future.result()
    _run_build((str(toolchain.compiler), *toolchain.target_flags, *toolchain.host_flags, "-shared",
                str(dispatch_object), *objects, *map(str, extra_objects), "-o", str(output), *toolchain.link_flags, *extra_link_flags), toolchain)
    return output


def _run_build(command, toolchain) -> None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise CodegenError(f"Building the Hexagon program library failed ({toolchain.name}, exit "
                           f"{result.returncode}).\nCommand: {' '.join(command)}\n{result.stderr.strip()}")


def toolchain_available(target: str) -> bool:
    factory = _TOOLCHAINS.get(str(target))
    if factory is None:
        return False
    compiler = factory().compiler
    return compiler.is_file()


__all__ = [
    "CppToolchain",
    "FTT_INCLUDE_DIR",
    "build_cpp_package",
    "resolve_toolchain",
    "toolchain_available",
    "validate_cpp_max_registers",
]
