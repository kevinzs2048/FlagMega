# Qwen4-35B-A3B INT4-gs32 on AMD Radeon 8060S (gfx1151)

Run Qwen4-35B-A3B symmetric INT4-gs32 (`amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32`) on AMD
RDNA3.5 (`amd-gfx1151`, Ryzen AI Max+ 395 / Radeon 8060S) with FlagMega's native HIP runtime:

- **Plain decode**: full-network HIP Graph with DP4A INT4-gs32 GEMV, GPU-resident Engram table
  lookup/dequant, and GQA-8 Split-KV Flash-Decoding for 32K context.
- **Chunked WMMA prefill**: online-dequant INT4-gs32 FP16 WMMA dense/MoE GEMM, 1-pass HC,
  WY-C32 GDN, and double-buffered QSA FlashAttention.
- **Speculative decoding (lossless greedy)**: full-graph **MTP** (`v64k` draft head) and
  **DFlash2** (`v64k` 5-layer diffusion block drafter + Top-16 / 7-step CandidateSelector) with
  zero-copy deferred-commit multi-token verification.

## Requirements

- AMD RDNA3.5 GPU (`gfx1151`, e.g. Ryzen AI Max+ 395 with >= 64 GB unified memory).
- ROCm (`hipcc` on `PATH`, or `ROCM_PATH` / `FLAGMEGA_HIPCC` set) and PyTorch (ROCm) + Triton.
- Official INT4-gs32 ONNX checkpoint directory (`amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32`)
  containing `embedding.onnx`, `text.onnx`, `engram.onnx` + external data shards, plus optional
  `mtp/mtp_35b_v64k.onnx` and/or `dflash2/dflash2_35b_v64k.onnx` draft checkpoints.

## Benchmark prefill and decode (Plain / MTP / DFlash2)

Run from the repository root with `MODEL_DIR` pointing to the INT4-gs32 checkpoint directory:

```sh
python examples/04-qwen4-35b-a3b/amd-gfx1151-int4-gs32/benchmark.py \
  --model-dir "$MODEL_DIR" \
  --modes plain mtp dflash2 \
  --max-new-tokens 128
```

Benchmark chunked WMMA prefill (`pp2048` / `pp32768`):

```sh
python examples/04-qwen4-35b-a3b/amd-gfx1151-int4-gs32/benchmark.py \
  --model-dir "$MODEL_DIR" \
  --modes prefill \
  --prefill-lens 2048 32768 \
  --max-seq 33024
```

## Verify greedy exact-match parity

Verify that MTP and DFlash2 produce 100% token-identical greedy output to the Plain baseline:

```sh
python examples/04-qwen4-35b-a3b/amd-gfx1151-int4-gs32/verify.py \
  --model-dir "$MODEL_DIR" \
  --max-new-tokens 128
```

## Notes

- Keep CU mode disabled (`+cumode` is not used on `gfx1151`).
- The HIP kernel shared library (`amd_int4_gs32_hip.cpp`) is compiled lazily on first run and
  cached under `${FLAGMEGA_CACHE_DIR:-$HOME/.cache/flagmega}`.
- See the [benchmark guide](../../../docs/guides/benchmarking.md) for measurement methodology.
