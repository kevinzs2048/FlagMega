# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Builds dump_ref.exe into $BIN, next to ggml-cpu.dll, against the llama.cpp libraries of step 5.
# Run env.ps1 in this window first.
$build = Join-Path $FLAGOS "build\llama.cpp"
$here = $PSScriptRoot
& $CLANG_CL /nologo /O2 /std:c++17 /EHsc "/I$LLAMA\include" "/I$LLAMA\ggml\include" "$here\dump_ref.cpp" `
    "/Fe$BIN\dump_ref.exe" "/Fo$env:TEMP\dump_ref.obj" /link "$build\src\llama.lib" "$build\ggml\src\ggml.lib" `
    "$build\ggml\src\ggml-base.lib"
if ($LASTEXITCODE -ne 0) { throw "dump_ref.cpp failed to build" }
