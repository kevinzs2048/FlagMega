# Qwen4-35B-A3B Q4_K_M on AMD Radeon 8060S (gfx1151)

Compile and run a batch-one Qwen4-35B-A3B Q4_K_M decoder on AMD RDNA3.5 (`amd-gfx1151`,
Ryzen AI Max+ 395 / Radeon 8060S) with native DP4A (`v_dot4_i32_iu8`) Q4_K/Q6_K kernels,
chunked FP16 WMMA prefill, HIP-Graph decode, and optional MTP speculative decoding.

## Requirements

- AMD RDNA3.5 GPU (`gfx1151`) with ROCm (`hipcc` on `PATH`, or `ROCM_PATH` / `FLAGMEGA_HIPCC` set).
- An AMD FlagTree build and FlagMega with the GGUF extra. See the
  [installation guide](../../../docs/start/installation.md).
- A Qwen4-35B-A3B `Q4_K_M` GGUF checkpoint (with Q5_0 PLE tables).
- Optional: a Qwen4-35B-A3B MTP draft GGUF for speculative decoding.

## Compile and verify

Run from the repository root. Set `CHECKPOINT` to the Q4_K_M GGUF file and `ARTIFACT` to the
output directory.

```sh
python examples/04-qwen4-35b-a3b/amd-gfx1151-q4_k_m/compile.py \
  --checkpoint "$CHECKPOINT" --output "$ARTIFACT"
```

The script compiles the full 40-layer decoder for `--target amd-gfx1151 --codegen-backend triton`
and verifies the emitted artifact.

## Benchmark prefill, decode, and MTP

With the GPU visible as `cuda:0` (HIP), run chunked WMMA prefill and HIP-Graph decode:

```sh
FLAGMEGA_RDNA_RESIDENT_LAUNCH=1 \
python examples/04-qwen4-35b-a3b/amd-gfx1151-q4_k_m/benchmark.py \
  --artifact "$ARTIFACT" --prompt-len 2048 --gen-tokens 128
```

To enable MTP speculative decoding and verify greedy exact-match parity against plain decode:

```sh
FLAGMEGA_RDNA_RESIDENT_LAUNCH=1 \
python examples/04-qwen4-35b-a3b/amd-gfx1151-q4_k_m/benchmark.py \
  --artifact "$ARTIFACT" --mtp-gguf "$MTP_GGUF" --num-drafts 2 --gen-tokens 128 --verify
```

## Notes

- Keep CU mode disabled (`+cumode` is not used on `gfx1151`).
- Native HIP prefill and MTP helper libraries are built lazily with `hipcc` on first run and
  cached under `${FLAGMEGA_CACHE_DIR:-$HOME/.cache/flagmega}`.
- See the [benchmark guide](../../../docs/guides/benchmarking.md) for timing boundaries and
  numerical gates.
