# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Builds everything after the sources are cloned: the compiler's Python environment, the FastRPC transport,
# llama.cpp with ggml-flagos, and the model library. Run it again after a failure: finished work is kept.
#
#   .\setup.ps1 -Python C:\path\to\x64\python.exe      the first time
#   .\setup.ps1                                        later
#   .\setup.ps1 -Force                                 after a change to FlagMega's kernels
param(
    [string]$Model = "qwen4-35b-a3b",   # or minicpm5-15b-a2.5b, minicpm-v-4.7-35b-a3b (env.ps1)
    [string]$Python,    # x64 Python 3.10 or 3.11; used once, to create $Root\venv-x64
    [string]$Root = (Get-Item $PSScriptRoot).Parent.Parent.Parent.Parent.FullName,
    [string]$Sdk,       # Hexagon SDK root, if not C:\Qualcomm\Hexagon_SDK\6.7.0.0
    [string]$Gguf,      # default: the model's file name in $Root\out\models
    [switch]$Force      # compile every program of the model again
)
$ErrorActionPreference = "Stop"
$envArgs = @{ Root = $Root; Model = $Model }
if ($Sdk) { $envArgs.Sdk = $Sdk }
. (Join-Path $PSScriptRoot "env.ps1") @envArgs
if (-not $Gguf) { $Gguf = $MODEL_GGUF }
$started = Get-Date

function Step([string]$text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Fail([string]$text) { Write-Host "`nsetup.ps1: $text" -ForegroundColor Red; exit 1 }
function Native([string]$exe, [string[]]$arguments) {
    $ErrorActionPreference = "Continue"   # a native tool's stderr is not an error; its exit code is
    & $exe @arguments 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail "$(Split-Path -Leaf $exe) failed with exit code $LASTEXITCODE" }
}

Step "Checking the machine and the sources"
if ((Get-CimInstance Win32_Processor).Architecture -ne 12) { Fail "this needs a Windows on Arm (ARM64) machine" }
$boot = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control").SystemStartOptions
if ($boot -notmatch "TESTSIGNING") { Fail "test signing is off: do step 1 of README.md and restart" }
$trusted = @(Get-ChildItem Cert:\LocalMachine\TrustedPublisher | ForEach-Object Thumbprint)
if (-not (Get-ChildItem Cert:\CurrentUser\My | Where-Object {
        $_.Subject -like "CN=FlagMega*" -and $trusted -contains $_.Thumbprint })) {
    Fail "no trusted CN=FlagMega* certificate for this user: do step 1 of README.md as this user"
}
if (-not (Test-Path (Join-Path $FLAGOS "ggml-flagos\providers\hexagon"))) {
    Fail "$FLAGOS has no hexagon provider: clone a ggml-flagos that includes it (step 2 of README.md)"
}
$rev = git -C $LLAMA rev-parse --short=7 HEAD
if ($rev -ne "d264076") { Write-Warning "llama.cpp is at $rev; this was checked with d264076" }
if (-not (Test-Path $Gguf)) { Fail "no model file ${Gguf}: put it there or pass -Gguf" }
$bytes = $MODELS[$Model].Bytes
if ((Get-Item $Gguf).Length -ne $bytes) {
    Write-Warning "$Gguf is not the file this was checked with ($bytes bytes); other tensor types can fail"
}
"Hexagon SDK $env:HEXAGON_SDK_ROOT; NPU driver found; test signing on; certificate found; llama.cpp $rev"

Step "1/4 Python for the compiler ($Root\venv-x64)"
if (-not (Test-Path $PY)) {
    if (-not $Python) { Fail "pass -Python <path of an x64 python.exe, 3.10 or 3.11> the first time" }
    if (-not (Test-Path $Python -PathType Leaf)) { Fail "no such file: $Python" }
    $arch = & $Python -c "import platform; print(platform.machine())"
    if ($arch -ne "AMD64") { Fail "$Python is $arch; the compiler needs x64 Python (ortools has no ARM64 build)" }
    Native $Python @("-m", "venv", (Join-Path $Root "venv-x64"))
    Native $PY @("-m", "pip", "install", "--upgrade", "pip")   # pip 23.0.1 cannot install torch from its index
}
function Ready {
    $ErrorActionPreference = "Continue"
    & $PY -c "import torch, ortools, jinja2, gguf, flagmega" 2>$null | Out-Null
    return $LASTEXITCODE -eq 0
}
if (-not (Ready)) {
    Native $PY @("-m", "pip", "install", "-r", (Join-Path $PSScriptRoot "requirements-hexagon.txt"))
    Native $PY @("-c", "import torch, ortools, jinja2, gguf, flagmega")
}
"ready"

Step "2/4 FastRPC transport and FlagMega's native runtime"
& (Join-Path $PSScriptRoot "build_host.ps1")

Step "3/4 llama.cpp with the ggml-flagos backend"
Native "cmake" @("-S", $FLAGOS, "-B", "$FLAGOS\build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_C_COMPILER=$CLANG_CL", "-DCMAKE_CXX_COMPILER=$CLANG_CL", "-DFLAGOS_LLAMA_CPP_DIR=$LLAMA",
    "-DGGML_FLAGOS_HEXAGON=ON", "-DGGML_FLAGOS_SPACEMIT=OFF", "-DGGML_OPENMP=OFF", "-DLLAMA_BUILD_TESTS=OFF")
Native "cmake" @("--build", "$FLAGOS\build", "--target", "ggml-flagos", "flagos-check-core", "llama-cli",
    "llama-server", "llama-bench", "llama-completion")
Native "$BIN\flagos-check-core.exe" @()

Step "4/4 The model library (about an hour the first time)"
$library = Join-Path $stage $spec.library
if ((Test-Path $library) -and -not $Force) {
    "already built: $library (-Force compiles it again)"
} else {
    $arguments = @((Join-Path $PSScriptRoot "build.py"), "--model", $Model, "--gguf", $Gguf)
    if ($Force) { $arguments += "--force" }
    Native $PY $arguments
}

$minutes = [math]::Round(((Get-Date) - $started).TotalMinutes)
Write-Host "`nsetup.ps1: done in $minutes min. Next: .\run.ps1 -Model $Model (or with server, bench)" `
    -ForegroundColor Green
