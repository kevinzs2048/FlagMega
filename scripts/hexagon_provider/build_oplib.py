"""Spike: a FlagMega Hexagon v73 op library for the exact test-backend-ops shapes of a few ggml ops.

    python build_oplib.py OUT

OUT/p<i>/ one artifact per program (generated_kernels.cpp, assets/rdata.bin when it has rdata),
OUT/libflagmega_oplib.so the multi-program DSP library (program i = line i of the manifest),
OUT/oplib.txt the manifest: program <id> <ggml op> <types> <ne...> <eps|-> then arg lines
    arg <name> <kind> <bytes> [<rdata file>]   kind: src0|src1|dst|ones|rdata|scratch (launch order)."""
import json, shutil, sys
from pathlib import Path
from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.artifacts import write_artifact
from flagmega.importer.checkpoint import MemoryCheckpoint
from flagmega.codegen.cpp.build import build_hexagon_program_library

QB = {"Q4_K": (144, 256), "Q8_0": (34, 32)}

def compile_module(b, out):
    m = b.build(entry="main")
    c = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(m).module
    write_artifact(c, out, target="hexagon-v73", checkpoint=MemoryCheckpoint({}, {}), emit_executable=True,
                   codegen_backend="cpp")

def elementwise(op, n, out):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t = ir.tensor_type("float32", [1, n])
    x = b.var("x", t, id="x")
    if op == "math.silu":
        y = b.call(op, [x], t, id="y"); b.function("main", [x], [y])
    else:
        z = b.var("z", t, id="z"); y = b.call(op, [x, z], t, id="y"); b.function("main", [x, z], [y])
    compile_module(b, out)

def rms(ne0, rows, eps, out):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t, w = ir.tensor_type("float32", [rows, ne0]), ir.tensor_type("float32", [ne0])
    x, g = b.var("x", t, id="x"), b.var("g", w, id="g")
    y = b.call("nn.rms_norm", [x, g], t, id="y", attrs={"epsilon": eps, "weight_bias": 0.0})
    b.function("main", [x, g], [y]); compile_module(b, out)

def get_rows(dt, V, D, n, out):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    attrs = {"padding_idx": None}
    if dt == "F32":
        tt = ir.tensor_type("float32", [V, D])
    else:
        bb, bk = QB[dt]; tt = ir.tensor_type("uint8", [V, D // bk * bb])
        attrs.update(weight_encoding=dt, output_data_type="float32")
    ids = b.var("ids", ir.tensor_type("int32", [n]), id="ids"); t = b.var("t", tt, id="t")
    y = b.call("nn.embedding", [ids, t], ir.tensor_type("float32", [n, D]), id="y", attrs=attrs)
    b.function("main", [t, ids], [y]); compile_module(b, out)  # ggml order: src0 = table, src1 = ids

def mul_mat(dt, N, K, M, out):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    bb, bk = QB[dt]
    x = b.var("x", ir.tensor_type("float32", [M, K]), id="x")
    w = b.var("w", ir.tensor_type("uint8", [N, K // bk * bb]), id="w")
    st = ir.tensor_type("float32", [(N + 127) // 128, (K + 127) // 128])
    s = b.call("builtin.splat_const", [], st, id="s", attrs={"value": 1.0})
    y = b.call("math.block_scaled_matmul", [x, w, s], ir.tensor_type("float32", [M, N]), id="y",
               attrs=dict(weight_block_n=128, weight_block_k=128, weight_encoding=dt, output_data_type="float32",
                          activation_quantization="int16_block32" if M == 1 else "fp16_hmx"))
    b.function("main", [w, x], [y]); compile_module(b, out)  # ggml order: src0 = weight, src1 = activations

# (ggml op, types, ne of dst/src0, eps, builder) -- the contiguous test-backend-ops cases
PROGRAMS = []
for eps in (1e-6, 1e-4, 1e-1, 10.0):
    PROGRAMS.append(("RMS_NORM", "f32", (64, 5, 4, 3), eps, lambda o, eps=eps: rms(64, 60, eps, o)))
for ne in ((128, 2, 2, 2), (5, 7, 11, 13)):
    n = ne[0] * ne[1] * ne[2] * ne[3]
    PROGRAMS.append(("UNARY_SILU", "f32", ne, None, lambda o, n=n: elementwise("math.silu", n, o)))
for ne in ((1, 1, 8, 1), (10, 5, 1, 1), (10, 5, 4, 1), (10, 5, 4, 3), (1, 1, 320, 320)):
    n = ne[0] * ne[1] * ne[2] * ne[3]
    for op, mop in (("ADD", "math.add"), ("MUL", "math.mul")):
        PROGRAMS.append((op, "f32,f32", ne, None, lambda o, n=n, mop=mop: elementwise(mop, n, o)))
for dt in ("F32", "Q4_K", "Q8_0"):
    PROGRAMS.append(("GET_ROWS", dt.lower() + ",i32", (256, 5, 4), None, lambda o, dt=dt: get_rows(dt, 5, 256, 4, o)))
PROGRAMS.append(("GET_ROWS", "f32,i32", (1, 8, 2), None, lambda o: get_rows("F32", 8, 1, 2, o)))
for dt in ("Q4_K", "Q8_0"):
    PROGRAMS.append(("MUL_MAT", dt.lower() + ",f32", (16, 1, 256), None, lambda o, dt=dt: mul_mat(dt, 16, 256, 1, o)))

def main():
    out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
    lines, sources, failed = [], [], []
    for i, (op, types, ne, eps, build) in enumerate(PROGRAMS):
        d = out / f"p{i}"
        shutil.rmtree(d, ignore_errors=True)
        try:
            build(d)
        except Exception as e:  # report, keep going: the library holds what compiles
            failed.append((i, op, ne, f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"))
            continue
        a = json.load(open(d / "artifact.json"))["codegen"]["runtime_binding"]
        pools = {p["name"]: p for p in a["pools"]}
        pid = len(sources)
        sources.append(str(d / "generated_kernels.cpp"))
        lines.append(f"program {pid} {op} {types} {' '.join(map(str, ne))} {eps if eps is not None else '-'} p{i}")
        for name in a["signature"]:
            if name in pools:
                kind = "rdata" if pools[name]["storage"] == "rdata" else "scratch"
                extra = f" p{i}/assets/rdata.bin" if kind == "rdata" else ""
                lines.append(f"arg {name} {kind} {pools[name]['nbytes']}{extra}")
            else:
                lines.append(f"arg {name} {'g' if name == 'g' else name} -")
        print(f"p{i} -> program {pid}: {op} {types} {ne} eps={eps} args={a['signature']}", flush=True)
    for f in failed:
        print("FAILED", *f, flush=True)
    (out / "oplib.txt").write_text("\n".join(lines) + "\n")
    lib = build_hexagon_program_library(sources, out / "libflagmega_oplib.so")
    print("LIBRARY", lib, len(sources), "programs")

if __name__ == "__main__":
    main()
