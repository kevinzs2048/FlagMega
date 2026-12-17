#!/bin/bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Build the hexagon_buffer_runner FastRPC transport and the FlagMega AP host library.
#   build.sh OUT_DIR
# Needs HEXAGON_SDK_ROOT (6.5.0.0), HEXAGON_TOOLS_ROOT (the Hexagon Tools, .../Tools) and aarch64-linux-gnu-gcc.
# Writes OUT_DIR/libhexagon_buffer_runner_skel.so (DSP side: its directory goes first on the board's
# ADSP_LIBRARY_PATH) and OUT_DIR/libflagmega_hexagon_host.so (AP side: FLAGMEGA_HEXAGON_HOST_LIBRARY).
set -euo pipefail
OUT=${1:?usage: build.sh OUT_DIR}
SDK=${HEXAGON_SDK_ROOT:?set HEXAGON_SDK_ROOT}
TOOLS=${HEXAGON_TOOLS_ROOT:?set HEXAGON_TOOLS_ROOT}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
INC=(-I "$SDK/incs" -I "$SDK/incs/stddef")
# IDL -> AP stub, DSP skel and their shared header.
"$SDK/ipc/fastrpc/qaic/bin/qaic" -m dll "${INC[@]}" -o "$OUT" "$HERE/hexagon_buffer_runner.idl"
# DSP: the runner and the skel in one shared object.
for src in "$HERE/hexagon_buffer_runner_dsp.c" "$OUT/hexagon_buffer_runner_skel.c"; do
  "$TOOLS/bin/hexagon-clang" -O2 -fPIC -mv73 -fno-strict-aliasing -DHEXAGON_BUFFER_RUNNER -I "$OUT" -I "$HERE" \
    "${INC[@]}" -I "$SDK/rtos/qurt/computev73/include/posix" -I "$SDK/rtos/qurt/computev73/include/qurt" \
    -c "$src" -o "$OUT/$(basename "${src%.c}").o"
done
PIC=$TOOLS/target/hexagon/lib/v73/G0/pic
"$TOOLS/bin/hexagon-clang++" -O3 -mv73 -mhvx -nostdlib++ -shared -fPIC -G0 \
  "$OUT/hexagon_buffer_runner_dsp.o" "$OUT/hexagon_buffer_runner_skel.o" "$PIC/libc++.a" "$PIC/libc++abi.a" \
  -Wl,--no-as-needed "$PIC/libc.so" -Wl,-soname,libhexagon_buffer_runner_skel.so \
  -o "$OUT/libhexagon_buffer_runner_skel.so"
# AP: the FlagMega host library with the generated stub.
aarch64-linux-gnu-gcc -O2 -fPIC -shared -I "$OUT" "${INC[@]}" "$HERE/../flagmega_hexagon_host.c" \
  "$OUT/hexagon_buffer_runner_stub.c" -L "$SDK/ipc/fastrpc/remote/ship/UbuntuARM_aarch64" -lcdsprpc \
  -o "$OUT/libflagmega_hexagon_host.so"
echo "built $OUT/libhexagon_buffer_runner_skel.so $OUT/libflagmega_hexagon_host.so"
