// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// The op library's expf (linked into libflagmega_oplib.so only; hidden, so every call in the library binds here
// and never to the DSP shell's libc).
//
// The Hexagon libc expf (h_expf; byte-identical in the board's fastrpc_shell_3, built with tools 8.6.05, and in
// tools 19's libc.a) returns 1.70141f (0x3fd9c7dc) instead of +inf for x > 88.0297 (0x42b00f34). ftt::sigmoid
// = 1 / (1 + expf(-x)) then gives 0.370 for x < -88.03 instead of ~0: test-backend-ops' SILU (inputs U(-150, 150))
// fails with NMSE ~0.1. Here: the libc code itself (renamed copy ftt_oplib_libc_expf, so results in range are the
// same bits as before), with the overflow side fixed to +inf.
extern "C" float ftt_oplib_libc_expf(float);
extern "C" __attribute__((visibility("hidden"))) float expf(float x) {
    if (x > 88.0296936f) return __builtin_inff();  // above h_expf's own threshold (its NaN/below paths unchanged)
    return ftt_oplib_libc_expf(x);
}
