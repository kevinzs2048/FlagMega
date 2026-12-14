# Examples

Runnable model tutorials. Each one states its checkpoint, hardware, exact commands, and what
it measures. None of them is a toy graph: every example compiles a real decoder, verifies the
artifact, runs it, and reports a result with its method.

| # | Model | Hardware | Format | What it teaches |
| --- | --- | --- | --- | --- |
| [01](01-llama3.2-1b-bf16/nvidia-h800/README.md) | Llama 3.2 1B Instruct BF16 | NVIDIA H800 (SM90) | safetensors | The end-to-end path: compile, verify, run, read logits and KV state |
| [02](02-qwen3-1.7b-bf16/amd-rdna/README.md) | Qwen3 1.7B BF16 | AMD RDNA3 / RDNA4 | safetensors | The AMD backend, a scripted run, and decode benchmarking |
| [03](03-qwen3.8-27b-iq4/nvidia-rtx5060ti/README.md) | Qwen3.8 27B IQ4_XS | NVIDIA RTX 5060 Ti 16 GB (SM120) | GGUF | Quantized weight streaming, MTP speculation, matched benchmarks, figure provenance |
| [04](04-qwen3.5-4b-gguf/qualcomm-qcs9075/README.md) | Qwen3.5 4B Q8_0 / Q4_K_M | Qualcomm QCS9075 (Hexagon v73 cDSP) | GGUF | The Hexagon C++ backend: a whole model on the DSP over FastRPC, prefill chunks, long-context decode on HMX |

## Before you run

1. Install FlagTree for your backend, then FlagMega — [Installation](../docs/start/installation.md).
2. Obtain the checkpoint from its publisher under its terms. Examples do not ship weights.
3. Set the device visibility variable explicitly (`CUDA_VISIBLE_DEVICES` or
   `HIP_VISIBLE_DEVICES`).
4. Use the target named in the example. The CLI default (`nvidia-sm90`) is not a detection
   mechanism.

Each README states the directory its commands run from. Examples 01 and 03 run from the
repository root; example 02 runs a script from the root as well.

## How to choose

- **New to FlagMega?** Start with 01. It is the shortest path from a checkpoint to a verified
  artifact and one decode step.
- **On AMD?** Start with 02. It shows the backend selection and a scripted run.
- **Interested in quantized decode or speculative decoding?** Read 03. It is the most
  demanding example: a 16 GB consumer card, IQ4_XS weight streaming, and an MTP draft built
  from the checkpoint's own layer.
- **Looking for the measurement method?** 03 is the reference; the rules it follows are in
  [Benchmarking](../docs/guides/benchmarking.md).

## What an example contains

| Piece | Purpose |
| --- | --- |
| `README.md` | Prerequisites, commands, result, and limitations |
| Scripts (`run.py`, `compile.py`, `benchmark/`, `mtp/`) | The path the README describes, in runnable form |
| `artifacts/` (03) | Latest real compiler dumps and generated code |
| `figures/` (03) | Figures plus their pinned sources and derived data |

Examples 01 and 02 are intentionally small: a README and, for 02, one script. Example 03 is a
worked engineering record; it keeps the harness, the numerical gates, and the figures that
support its numbers.

## Reporting an example failure

Include the example number, the command, the target, the checkpoint identity (not the
weights), and the full error. If the failure is in the example's harness, open an issue; if it
is a compiler or backend failure, the [troubleshooting guide](../docs/troubleshooting.md) has
the first pass.

## Next

- [First model](../docs/start/first-model.md) — the generic version of example 01.
- [Benchmarking](../docs/guides/benchmarking.md) — how example 03 justifies its numbers.
- [QQ group 1085142103](../docs/community/qq.md) — ask about a target-specific failure.
