# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Builds into $OUT, after `. .\env.ps1`:
#   libhexagon_buffer_runner_skel.so   DSP side of the FastRPC transport (Hexagon v81)
#   flagmega_hexagon_host.dll          Windows ARM64 side of the transport
#   flagmega_rt.dll                    FlagMega's native runtime (prefill planner, KV, manifest reader)
$ErrorActionPreference = "Stop"
$src = Join-Path $PSScriptRoot "host"
$transport = Join-Path $FM "src\flagmega\runtime\device\hexagon_host\transport"
$native = Join-Path $FM "src\flagmega\runtime\native"
$hex = Join-Path $env:HEXAGON_TOOLS_ROOT "bin"
$pic = Join-Path $env:HEXAGON_TOOLS_ROOT "target\hexagon\lib\v81\G0\pic"
$inc = Join-Path $env:HEXAGON_SDK_ROOT "incs"
$qurt = Join-Path $env:HEXAGON_SDK_ROOT "rtos\qurt\computev81\include"

function Run([string]$exe, [string[]]$arguments) {
    # Windows PowerShell turns a native tool's stderr into errors, so look only at the exit code.
    $ErrorActionPreference = "Continue"
    & $exe @arguments 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}

Push-Location $OUT
try {
    Run (Join-Path $env:HEXAGON_SDK_ROOT "ipc\fastrpc\qaic\bin\qaic.exe") @(
        "-m", "dll", "-I", $inc, "-I", "$inc\stddef", "-o", $OUT, "$src\hexagon_buffer_runner.idl")

    $dsp = @("-O2", "-fPIC", "-mv81", "-fno-strict-aliasing", "-DHEXAGON_BUFFER_RUNNER", "-I", $OUT, "-I", $src,
        "-I", $transport, "-I", $inc, "-I", "$inc\stddef", "-I", "$qurt\posix", "-I", "$qurt\qurt")
    Run "$hex\hexagon-clang.exe" ($dsp + @("-c", "$src\hexagon_buffer_runner_dsp_win.c", "-o", "runner_dsp.o"))
    Run "$hex\hexagon-clang.exe" ($dsp + @("-c", "hexagon_buffer_runner_skel.c", "-o", "runner_skel.o"))
    Run "$hex\hexagon-clang++.exe" @("-O3", "-mv81", "-mhvx", "-nostdlib++", "-shared", "-fPIC", "-G0",
        "runner_dsp.o", "runner_skel.o", "$pic\libc++.a", "$pic\libc++abi.a",
        "-Wl,-soname,libhexagon_buffer_runner_skel.so", "-o", "libhexagon_buffer_runner_skel.so")

    Run "armasm64" @("-nologo", "$src\arm64_cache_flush.asm", "-o", "arm64_cache_flush.obj")
    Run "lib" @("/nologo", "/def:$src\libcdsprpc.def", "/machine:ARM64", "/out:libcdsprpc.lib")
    Run "cl" @("/nologo", "/O2", "/LD", "/D_WIN32_WINNT=0x0A00", "/I$OUT", "/I$inc", "/I$inc\stddef",
        "$src\flagmega_hexagon_host_win.c", "hexagon_buffer_runner_stub.c", "arm64_cache_flush.obj", "libcdsprpc.lib",
        "/Fe:flagmega_hexagon_host.dll")

    Run $CLANG_CL @("/nologo", "/O2", "/std:c11", "/DFMR_BUILDING_DLL", "/LD", "$native\flagmega_rt_plan.c",
        "$native\flagmega_rt_kv.c", "$native\flagmega_rt_manifest.c", "/Fe:flagmega_rt.dll")
} finally { Pop-Location }
Get-ChildItem $OUT -File | Where-Object { $_.Extension -in ".dll", ".so" } | Select-Object Name, Length
