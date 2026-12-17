# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One command from a Qwen3.5 GGUF to a FlagMega build the ggml-flagos Hexagon provider loads (llama.cpp owns the
weights and the KV cache):

    python scripts/hexagon_provider/build_ggml.py --gguf Qwen3.5-4B-Q4_K_M.gguf --out OUT [--context 18432]

1. examples/06-qwen3.5-4b/qualcomm-qcs9075-gguf/build.py: every part's decode and prefill artifacts with llama.cpp's
   KV layout (one block of the whole context). A GGUF build records its weights as GGUF byte ranges (rdata index v5).
2. flagmega.export.hexagon_chunks: the sources rewritten for the provider's rdata chunks, with the chunk table compiled
   in. Weights are named from those declarations, never by matching bytes.
3. The part libraries built from them: OUT/.ggml/lib/prefill<first size>-s<i>/libflagmega_programs.so (build.py's
   own libraries, without chunks, stay for FlagMega's HexagonPipelineBackend).
4. export.ggml_hexagon: OUT/decode-s<i>/assets/ggml/ (the manifest takes the chunks from the libraries' tables).

Steps 2-4 run alone on an existing step-1 build with --from-step 2. Needs the Hexagon SDK and Tools (as build.py)
and llama.cpp's gguf-py on PYTHONPATH.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "examples" / "06-qwen3.5-4b" / "qualcomm-qcs9075-gguf" / "build.py"


def step(name):
    print(f"== {name}", flush=True)
    return time.time()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", default="0-9,10-21,22-31", help="decoder layer ranges (default: Qwen3.5-4B)")
    ap.add_argument("--prefill-sizes", default="320,256,64,32,8,2", help="largest first")
    ap.add_argument("--context", type=int, default=18432, help="KV cells per sequence (a multiple of 256)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--from-step", type=int, default=1, choices=(1, 2))
    ap.add_argument("--all-logits", action="store_true",
                    help="the last part's prefill chunks return every row's logits (llama-perplexity); use small sizes")
    args = ap.parse_args()
    if args.context % 256:
        raise SystemExit("--context must be a multiple of 256")
    out, gguf = args.out.resolve(), args.gguf.resolve()
    sizes = [int(n) for n in args.prefill_sizes.split(",") if n]
    nparts = len(args.parts.split(","))
    programs = ["decode"] + [f"prefill{n}" for n in sizes]

    if args.from_step <= 1:
        t = step("1. FlagMega artifacts")
        subprocess.run([sys.executable, str(BUILD), "--gguf", str(gguf), "--out", str(out), "--parts", args.parts,
                        "--prefill-sizes", args.prefill_sizes, "--num-blocks", str(args.context // 256),
                        "--kv-layout", "llama", "--jobs", str(args.jobs)] + (["--all-logits"] if args.all_logits else []),
                       check=True)
        print(f"   {time.time() - t:.0f} s", flush=True)

    from flagmega.export import hexagon_chunks
    from flagmega.export.ggml_hexagon import GgufFile, declared_names, library_chunks, main as export_main, \
        rdata_entries
    from flagmega.codegen.cpp.build import build_hexagon_program_library

    work = out / ".ggml"
    work.mkdir(exist_ok=True)
    t = step("2. rdata chunks and the rewritten sources")
    g = GgufFile(str(gguf))
    for i in range(nparts):
        decode = out / f"decode-s{i}"
        entries, _, index = rdata_entries(decode)
        if "programs" not in index:
            raise SystemExit(f"{decode}: rdata index without source declarations (not a v5 GGUF build)")
        names = declared_names(g, index, decode)
        named = [(o, n, names.get(o)) for o, n in entries]
        chunks, total = hexagon_chunks.chunks_of(named)
        print(f"   s{i}: {len(entries)} entries, {len(names)} GGUF tensors, {len(chunks)} chunks, {total} bytes", flush=True)
        for p in programs:
            text = (out / f"{p}-s{i}" / "generated_kernels.cpp").read_text()
            target = work / f"ck-s{i}" / p / "generated_kernels.cpp"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(hexagon_chunks.transform(text, chunks)[0])

    # Beside build.py's own libraries (FlagMega's HexagonPipelineBackend loads those: no chunk arguments).
    t = step("3. part libraries (OUT/.ggml/lib)")
    libdir = work / "lib"
    for i in range(nparts):
        target = libdir / f"{programs[1] if sizes else 'decode'}-s{i}" / "libflagmega_programs.so"
        target.parent.mkdir(parents=True, exist_ok=True)
        lib = build_hexagon_program_library([str(work / f"ck-s{i}" / p / "generated_kernels.cpp") for p in programs],
                                            str(target), target="hexagon-v73")
        chunks = library_chunks(lib)
        if chunks is None:
            raise SystemExit(f"{lib}: no chunk table")
        print(f"   {lib}: {len(chunks)} chunks", flush=True)
    print(f"   {time.time() - t:.0f} s", flush=True)

    step("4. ggml export")
    export_main(["--gguf", str(gguf), "--build", str(out), "--libs", str(libdir), "--kv-layout", "llama",
                 "--parts", str(nparts), "--prefill-sizes", args.prefill_sizes])
    print("BUILD_GGML_DONE", flush=True)


if __name__ == "__main__":
    main()
