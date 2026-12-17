# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Dot-source this in every PowerShell window:  . .\env.ps1 -Root D:\fm
# It finds the Hexagon SDK, the MSVC ARM64 tools and the NPU driver, and sets what the build and the run need.
param(
    [string]$Root = (Join-Path $HOME "fm"),   # holds FlagMega, ggml-flagos, llama.cpp, venv-x64
    [string]$Sdk = $(if ($env:HEXAGON_SDK_ROOT) { $env:HEXAGON_SDK_ROOT } else { "C:\Qualcomm\Hexagon_SDK\6.7.0.0" })
)

$FM = Join-Path $Root "FlagMega"
$FLAGOS = Join-Path $Root "ggml-flagos"
$LLAMA = Join-Path $Root "llama.cpp"
$OUT = Join-Path $Root "out"
$BIN = Join-Path $FLAGOS "build\bin"
$PY = Join-Path $Root "venv-x64\Scripts\python.exe"
$CLANG_CL = "C:\Program Files\LLVM\bin\clang-cl.exe"
New-Item -ItemType Directory -Force -Path (Join-Path $OUT "models") | Out-Null

# Hexagon SDK and compiler
$tools = Get-ChildItem (Join-Path $Sdk "tools\HEXAGON_Tools") -Directory -ErrorAction SilentlyContinue |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $tools) { throw "No Hexagon Tools under $Sdk; pass -Sdk <Hexagon SDK 6.7.0.0 root>" }
$env:HEXAGON_SDK_ROOT = $Sdk
$env:HEXAGON_TOOLS_ROOT = Join-Path $tools.FullName "Tools"

# MSVC ARM64 environment. vcvarsall.bat can leave out the MSVC directories themselves, so add them when missing.
if ($env:INCLUDE -notlike "*MSVC*") {
    $vcvars = @("C:\Program Files (x86)", "C:\Program Files") | ForEach-Object {
        $base = $_
        "BuildTools", "Community", "Professional", "Enterprise" | ForEach-Object {
            "$base\Microsoft Visual Studio\2022\$_\VC\Auxiliary\Build\vcvarsall.bat" }
    } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $vcvars) { throw "Visual Studio 2022 C++ build tools not found" }
    cmd /c "`"$vcvars`" arm64 >nul 2>&1 && set" | ForEach-Object {
        if ($_ -match '^(.*?)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] } }
    if ($env:INCLUDE -notlike "*MSVC*") {
        $msvc = Get-ChildItem (Join-Path (Split-Path (Split-Path (Split-Path $vcvars))) "Tools\MSVC") -Directory |
            Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
        $env:INCLUDE = "$($msvc.FullName)\include;$env:INCLUDE"
        $env:LIB = "$($msvc.FullName)\lib\arm64;$env:LIB"
        $env:PATH = "$($msvc.FullName)\bin\Hostarm64\arm64;$env:PATH"
    }
}

# NPU driver: libcdsprpc.dll and the DSP-side system libraries
$npu = Get-ChildItem "C:\Windows\System32\DriverStore\FileRepository" -Directory -Filter "qcnspmcdm*" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $npu) { throw "Hexagon NPU driver (qcnspmcdm*) not found" }
$stage = Join-Path $OUT "stage"
$env:PATH = "$BIN;$OUT;$($npu.FullName);$env:PATH"
$env:ADSP_LIBRARY_PATH = "$stage;$($npu.FullName)\CDSP;$($npu.FullName)"

# Compiler
$env:FLAGMEGA_WORK_DIR = $OUT
$env:PYTHONPATH = "$FM\src;$LLAMA\gguf-py"
$env:PYTHONUTF8 = "1"

# Runtime: the backend, FlagMega's two host libraries, and the compiled model
$env:GGML_BACKEND_PATH = Join-Path $BIN "ggml-flagos.dll"
$env:FLAGMEGA_RT_LIBRARY = Join-Path $OUT "flagmega_rt.dll"
$env:FLAGMEGA_HEXAGON_HOST_LIBRARY = Join-Path $OUT "flagmega_hexagon_host.dll"
$env:FLAGOS_HEXAGON_LIBS = Join-Path $stage "libqwen4_35b_ggml.so"
$env:FLAGOS_HEXAGON_PARTS = "@" + (Join-Path $OUT "qwen4-35b-a3b\parts.txt")
$env:FLAGOS_HEXAGON_DEVICES = "1"
$env:FLAGOS_HEXAGON_DELAYED_RDATA = "2"
$env:FLAGOS_HEXAGON_KEEP_VTCM = "1"
