"""Build the FlagMega Hexagon v73 artifacts of a Qwen3.5 GGUF on the host (x86, Hexagon SDK + Tools).

    python build.py --gguf Qwen3.5-4B-Q8_0.gguf --out OUT

For every part (a range of decoder layers, one cDSP session each) it writes
  OUT/decode-s<i>             one token per call   (numerics hexagon-v73-decode)
  OUT/prefill<N>-s<i>         N tokens per call    (numerics hexagon-v73-prefill-fp16-softmax), for each --prefill-sizes N
and the part's program library OUT/prefill<first N>-s<i>/libflagmega_programs.so (program 0: decode, program 1 + k:
the k-th prefill size), where HexagonPipelineBackend looks for it. Byte-identical rdata images are hard-linked.
"""
import argparse
import concurrent.futures
import filecmp
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

SIZES = "320,288,256,224,192,160,128,96,64,32,16,8,4,2"


def build_one(gguf, layers, out, role, prefill, num_blocks, block_size=256, all_logits=False):
    """One artifact: import the layer range, compile for hexagon-v73, write the executable artifact."""
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.importer.checkpoint import checkpoint_from_path
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions
    checkpoint = checkpoint_from_path(gguf)
    options = dict(layers=layers, num_blocks=num_blocks, block_size=block_size, part=role,
                   numerics="hexagon-v73-prefill-fp16-softmax" if prefill else "hexagon-v73-decode")
    if prefill:
        # A prefill chunk ends in its last row's logits, so a prompt never needs a decode step (all_logits: every
        # row's, for perplexity runs; the last row is then the chunk's last row of that output).
        options.update(execution_phase="prefill", num_tokens=prefill, last_logits=role == "suffix" and not all_logits)
    module = Qwen35DenseImporter(checkpoint, **options).import_module()
    compiled = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(module).module
    write_artifact(compiled, out, target="hexagon-v73", checkpoint=checkpoint, emit_executable=True,
                   codegen_backend="cpp")


def parse_parts(text):
    parts = []
    for item in text.split(","):
        first, last = (int(x) for x in item.split("-"))
        parts.append(tuple(range(first, last + 1)))
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", default="0-9,10-21,22-31",
                        help="decoder layer ranges, one cDSP session each (default: Qwen3.5-4B, 32 layers)")
    parser.add_argument("--prefill-sizes", default=SIZES, help="prefill chunk sizes (tokens per call), largest first")
    parser.add_argument("--num-blocks", type=int, default=16, help="KV cache blocks of 256 tokens (16 = 4096 context)")
    parser.add_argument("--kv-layout", choices=("paged", "llama"), default="paged",
                        help="paged: num-blocks blocks of 256 tokens; llama: one block of the whole context, i.e. "
                             "llama.cpp's KV tensors ([layer][K/V][cell][kv head][dim]), so a ggml host owns the KV")
    parser.add_argument("--jobs", type=int, default=2,
                        help="artifacts compiled at once (each holds one rdata image, up to 1.8 GB, until linked)")
    parser.add_argument("--all-logits", action="store_true",
                        help="prefill chunks of the last part return every row's logits (perplexity), not the last row's")
    parser.add_argument("--one", nargs=6, metavar=("LAYERS", "OUT", "ROLE", "PREFILL", "NUM_BLOCKS", "BLOCK_SIZE"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        layers, out, role, prefill, blocks, block_size = args.one
        build_one(args.gguf, tuple(int(x) for x in layers.split(":")), Path(out), role, int(prefill), int(blocks),
                  int(block_size), args.all_logits)
        return 0

    blocks, block_size = (1, 256 * args.num_blocks) if args.kv_layout == "llama" else (args.num_blocks, 256)
    parts = parse_parts(args.parts)
    sizes = [int(n) for n in args.prefill_sizes.split(",") if n]
    roles = ["prefix"] + ["middle"] * (len(parts) - 2) + ["suffix"] if len(parts) > 1 else ["prefix"]
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = []
    for i, (layers, role) in enumerate(zip(parts, roles)):
        jobs.append((layers, args.out / f"decode-s{i}", role, 0))
        jobs += [(layers, args.out / f"prefill{n}-s{i}", role, n) for n in sizes]

    kept, lock = {}, threading.Lock()

    def share(out):
        """Hard-link the artifact's rdata to an identical image of the same part already built (prefill chunks
        of a part share their weights), right away, so the build never holds more than a few copies."""
        image = out / "assets" / "rdata.bin"
        with lock:
            images = kept.setdefault(out.name.split("-s")[-1], [])
            same = next((k for k in images if filecmp.cmp(k, image, shallow=False)), None)
            if same is None:
                images.append(image)
            else:
                image.unlink()
                os.link(same, image)

    def run(job):
        layers, out, role, prefill = job
        started = time.time()
        with open(f"{out}.log", "w") as log:
            code = subprocess.call([sys.executable, __file__, "--gguf", str(args.gguf), "--out", str(args.out),
                                    "--one", ":".join(map(str, layers)), str(out), role, str(prefill),
                                    str(blocks), str(block_size)] + (["--all-logits"] if args.all_logits else []),
                                   stdout=log, stderr=subprocess.STDOUT)
        if code == 0:
            share(out)
        print(f"{out.name}: {'ok' if code == 0 else f'FAILED (exit {code}, see {out}.log)'} "
              f"{time.time() - started:.0f} s", flush=True)
        return code

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        if any(list(pool.map(run, jobs))):
            return 1

    # Program libraries: decode then the prefill sizes, in the first prefill directory of each part (linked at once).
    from flagmega.codegen.cpp.build import build_hexagon_program_library

    def library(i):
        sources = [args.out / f"decode-s{i}" / "generated_kernels.cpp"]
        sources += [args.out / f"prefill{n}-s{i}" / "generated_kernels.cpp" for n in sizes]
        target = (args.out / f"prefill{sizes[0]}-s{i}" if sizes else args.out / f"decode-s{i}") / "libflagmega_programs.so"
        return build_hexagon_program_library([str(s) for s in sources], str(target))

    with concurrent.futures.ThreadPoolExecutor(len(parts)) as pool:
        for path in pool.map(library, range(len(parts))):
            print(path, flush=True)
    print("BUILD_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
