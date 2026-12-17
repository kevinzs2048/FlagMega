# Environment

Only the variables below are user-facing. Everything else under `FLAGMEGA_*` is an internal
development or tuning knob; it is not a compatibility surface, and a specific name may change
without a deprecation.

## Install and backend

| Variable | Values | Effect |
| --- | --- | --- |
| `FLAGTREE_BACKEND` | `nvidia` (default), `amd` | Selects the FlagTree backend at build/install time. |
| `FLAGTREE_TLE` | `1` | Builds FlagTree with Triton Language Extensions, which FlagMega's generated kernels use. |
| `FLAGTREE_FLAGMEGA` | `0` | Disables FlagTree's `flagmega` console entry point and its extra installation dependencies. |
| `PYTHONPATH` | `src` | Development only: run from the checkout without installing. Do not use in CI or reports. |

Example NVIDIA build (the `env -u` keeps a leftover AMD setting out of the build):

```sh
env -u FLAGTREE_BACKEND FLAGTREE_TLE=1 python -m pip install ./FlagTree
```

Example AMD build:

```sh
FLAGTREE_BACKEND=amd FLAGTREE_TLE=1 python -m pip install ./FlagTree
```

## Device visibility

| Variable | Platform | Effect |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | NVIDIA | Restricts visible CUDA devices. `0` means the first visible GPU. |
| `HIP_VISIBLE_DEVICES` | AMD | Restricts visible ROCm devices. |

Set these explicitly in scripts. A test or benchmark that runs on "whatever GPU is free" is
not reproducible.

## CUDA Graph replay

| Variable | Value | Effect |
| --- | --- | --- |
| `FLAGMEGA_DISABLE_CUDA_GRAPH` | `1` | Uses direct kernel submission for eligible NVIDIA Triton decode artifacts. |

Otherwise the runtime can capture a whole decode step when the prepared launches use
ordinary single-device execution and eligible scratch storage. The first `run_into()`
with a buffer binding submits kernels directly. Reusing that binding allows CUDA Graph
capture and replay. `run()` submits kernels directly with freshly allocated outputs.

## CPU test reproducibility

The CPU suite is run with GPUs hidden and single-threaded math libraries:

```sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -n 32 --dist worksteal -m 'not gpu and not multi_gpu'
```

| Variable | Why |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=` (empty) | Hides GPUs so CPU tests cannot accidentally use one. |
| `OMP_NUM_THREADS=1` | Avoids oversubscription with `-n 32`. |
| `MKL_NUM_THREADS=1` | Same, for MKL-backed NumPy. |
| `OPENBLAS_NUM_THREADS=1` | Same, for OpenBLAS-backed NumPy. |

## Agent skill

| Variable | Default | Effect |
| --- | --- | --- |
| `CODEX_HOME` | `~/.codex` | Where Codex looks for skills; the developer skill goes under `$CODEX_HOME/skills`. |
| `FLAGMEGA_CODEX_SANDBOX` | `danger-full-access` | Sandbox mode passed to `codex exec -s` for `flagmega opt dispatch --kind codex`. An empty value uses the default. |

## Internal knobs

`FLAGMEGA_*` variables fall into a few groups:

- solver controls (`FLAGMEGA_LAYOUT_SOLVE_*`, `FLAGMEGA_AD_SOLVE_*`) for allocation and
  distribution search;
- codegen/ABI controls (`FLAGMEGA_CPP_*`, `FLAGMEGA_IR_VERSION`, `FLAGMEGA_CPP_ABI_VERSION`);
- packing scratch (`FLAGMEGA_RDATA_EXTENT_TMPDIR`), a directory for temporary readonly extents when range-copy assembly is allowed;
- program and grid controls (`FLAGMEGA_KERNEL_PROGRAMS`, `FLAGMEGA_GRID_MESH`,
  `FLAGMEGA_PROGRAM_EXECUTION`);
- target-specific tuning (`FLAGMEGA_QKV_*`, `FLAGMEGA_FUNCTION_OFFSET_TABLES`).

The Qwen4 ModelOpt importer reads `FLAGMEGA_QWEN4_INT8_SCALE_DTYPE` for packed INT8
projections. Scales default to `float32` and can use `float16`. With
`FLAGMEGA_QWEN4_PACK_DENSE_INT8=1`, setting `FLAGMEGA_QWEN4_FUSE_INT8_PROJECTIONS=1`
groups same-input attention and shared-expert matrices into larger INT8 GEMVs.

For the Qwen4 ModelOpt `x=1/b` decode with `FLAGMEGA_QWEN4_INT8_FP32_STREAMS=1`,
the following optional settings select SM120 Triton schedules.

| Variable (set to `1`) | Effect |
| --- | --- |
| `FLAGMEGA_QWEN4_HYBRID_Q6K_Q8` | Packs dense attention and shared-expert projections in Q6_K, hyper-connections in block-32 FP16-scaled INT8 (`hc8`), and the language-model head, token embeddings, and PLE host tables in block-32 `Q8_0` alongside native ModelOpt NVFP4 routed experts. |
| `FLAGMEGA_HOST_Q8_CACHE_DIR` | Directory path (non-boolean) used to cache and reuse content-verified `Q8_0` host lookup and embedding snapshots across builds. |
| `FLAGMEGA_QWEN4_PACK_DENSE_Q6_K` | Packs the GDN and QSA input and output projections in Q6_K within the packed INT8 FP32 streams profile. |
| `FLAGMEGA_QWEN4_INT8_REUSE_ROWS` | Selects INT8 GEMV tiles that reuse FP32 activations across four rows per warp. |
| `FLAGMEGA_QWEN4_PREACTIVATE_NVFP4` | Applies routed SwiGLU in the gate/up kernel and reads activated FP32 rows in the down kernel. |
| `FLAGMEGA_QWEN4_OVERLAP_GATHER` | Overlaps mapped expert copies on a second CUDA stream with the shared expert and resident routed projections. |
| `FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS` | Sets the maximum number of evictable NVFP4 slots per layer during overlapped decode. A value of `0` pins the entire resident bank and lets the routing kernel plan copies into the staging pool. |
| `FLAGMEGA_QWEN4_SCREEN_INT8_HEAD` | Stores the signed INT8 codes as contiguous 4/2/2-bit planes with the original FP16 block scales. The first pass publishes midpoint logits and bounds. Refinement recomputes every possible greedy winner with all eight bits. |
| `FLAGMEGA_QWEN4_SM120_DECODE_TUNING` | With INT8 head screening enabled, starts with the high four bits, sets a cutoff using exact seed logits, and loads the middle and low planes for progressively smaller candidate lists. Enables the SM120 routed and HC schedules and fuses routed accumulation into residual injection. The example exposes this setting as `--sm120-decode-tuning`. |
| `FLAGMEGA_QWEN4_QSA_BF16_NORMS` | Rounds the QSA RMS normalization inputs and intermediate RoPE outputs to BF16 inside the fused kernels. |
| `FLAGMEGA_QWEN4_BF16_RESIDUALS` | Rounds HC residual updates to BF16 at their original boundary while using FP32 for stream storage. |

For AMD RDNA3.5 (`amd-gfx1151`) Qwen4-35B-A3B decode and native HIP prefill/speculative runtimes:

| Variable | Effect |
| --- | --- |
| `FLAGMEGA_RDNA_RESIDENT_LAUNCH` | Set to `1` to allow HIP Graph capture on cooperative resident RDNA launches in host-staged decode. |
| `FLAGMEGA_HIPCC` | Path to a specific `hipcc` executable used to build native AMD HIP runtime libraries (`amd_wmma_hip.cpp`, `amd_mtp_hip.cpp`, `amd_int4_gs32_hip.cpp`). Falls back to `HIPCC`, `ROCM_PATH/bin/hipcc`, `PATH`, `_rocm_sdk_devel`, and `/opt/rocm/bin/hipcc`. |
| `FLAGMEGA_CACHE_DIR` | Directory where compiled AMD HIP runtime shared libraries (`.so`) are cached (default: `~/.cache/flagmega`). |

The C++ renderer reads its `FLAGMEGA_CPP_*` tuning knobs through `CppCodegenConfig` at
render time. The package records that configuration in `codegen.cpp_codegen_config`,
which the runtime uses to verify serial programs. The BI-V150 target reads
`FLAGMEGA_QKV_*` through `IluvatarTargetConfig` for each compile or stage invocation.
An explicitly supplied config takes precedence over the environment.

Other knobs are read where the associated feature is implemented. Do not set one because a search
result suggested it; use the documented CLI option when one exists. If a knob is needed to
reproduce a published result, the page that publishes the result names it.

## Next

- [Installation](../start/installation.md) — the full install matrix.
- [Troubleshooting](../troubleshooting.md) — when an environment variable is not the problem.
- [CLI reference](cli.md) — the supported way to change behavior.
