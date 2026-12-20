# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Runs the model on the NPU with llama.cpp, after setup.ps1. Run one NPU process at a time.
#
#   .\run.ps1                              complete a prompt (default "The capital of France is")
#   .\run.ps1 -Prompt "Why is the sky blue?" -Tokens 200
#   .\run.ps1 server                       OpenAI-compatible server on http://127.0.0.1:8080/v1
#   .\run.ps1 bench                        llama-bench, prompt 512 to 32768 tokens and generation
#
# -Extra passes more arguments to the llama.cpp program, for example  -Extra '--top-k','40'
param(
    [ValidateSet("complete", "server", "bench")][string]$Mode = "complete",
    [string]$Model = "qwen4-35b-a3b",   # the same as for setup.ps1
    [string]$Prompt = "The capital of France is",
    [int]$Tokens = 64,
    [int]$Port = 8080,
    [string]$Root = (Get-Item $PSScriptRoot).Parent.Parent.Parent.Parent.FullName,
    [string]$Sdk,
    [string]$Gguf,
    [string[]]$Extra = @()
)
$ErrorActionPreference = "Stop"
$envArgs = @{ Root = $Root; Model = $Model }
if ($Sdk) { $envArgs.Sdk = $Sdk }
. (Join-Path $PSScriptRoot "env.ps1") @envArgs
if (-not $Gguf) { $Gguf = $MODEL_GGUF }
if (-not (Test-Path $env:FLAGOS_HEXAGON_LIBS)) { throw "no model library: run .\setup.ps1 -Model $Model first" }

# llama.cpp's context must equal the KV capacity the library was built for.
$manifest = Join-Path $MODEL_OUT "decode-s0\assets\ggml\manifest.txt"
$ctx = ((Get-Content $manifest | Where-Object { $_ -like "capacity *" }) -split " ")[1]

# What the library leaves on the CPU (for Qwen4: token embedding, per-layer embedding, hc_head and the output head).
$place = @($spec.cpu_tensors | ForEach-Object { "$_=CPU" })
# llama.cpp keeps the token embedding on the CPU by itself; this library reads it on the NPU.
if (-not $spec.host_embedding) { $place += '^token_embd\.weight=FlagOS:Hexagon:0' }
# -lzm on: the 13.4 GB per-layer (n-gram) embedding stays on the SSD and its rows are read on demand. llama.cpp turns
# this off by itself for a device without mmap; in RAM, the table leaves Windows about 2 GB free while the model loads.
$npu = "-m", $Gguf, "-dev", "FlagOS:Hexagon:0", "-ngl", "99", "-t", "12", "-b", "1024", "-ub", "1024", `
    "-lzm", "on"
Write-Host "Loading the model and packing its weights for the NPU takes about 3 minutes." -ForegroundColor Cyan
# llama.cpp logs to stderr. Windows PowerShell turns that into error records when the output is redirected, and
# "Stop" would end the script on the first one, so only the exit code counts from here on.
$ErrorActionPreference = "Continue"

switch ($Mode) {
    "complete" {
        & "$BIN\llama-completion.exe" @npu -c $ctx -fit off -ot ($place -join ",") --temp 0 -n $Tokens -no-cnv `
            -p $Prompt @Extra
    }
    "server" {
        Write-Host "Ready when http://127.0.0.1:$Port/health returns ok." -ForegroundColor Cyan
        & "$BIN\llama-server.exe" @npu -c $ctx -np 1 -fit off -ot ($place -join ",") --port $Port @Extra
    }
    "bench" {
        & "$BIN\llama-bench.exe" @npu -fa 1 -r 2 -ot ($place -join ";") -p 512,1024,4096,16384,32768 -n 128 @Extra
    }
}
exit $LASTEXITCODE
