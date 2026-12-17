#!/bin/bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Build libflagmega_rt.so (the FlagMega runtime C API, flagmega_rt.h) next to this script, or at OUT.
#   build.sh [OUT]       CC: the C compiler for the host the runtime runs on (default cc)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/libflagmega_rt.so}
${CC:-cc} -O2 -std=c11 -Wall -Wextra -Werror -fPIC -shared "$HERE/flagmega_rt_plan.c" "$HERE/flagmega_rt_kv.c" \
    "$HERE/flagmega_rt_manifest.c" -lm -o "$OUT"
echo "built $OUT"
