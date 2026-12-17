# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A FlagMega Hexagon v73 op library for the exact (contiguous, non-broadcast) test-backend-ops cases of a few ggml ops.

    python build_oplib.py OUT [--only REGEX] [--jobs N]

OUT/p<i>/ one artifact per program (generated_kernels.cpp, assets/rdata.bin when it has rdata),
OUT/libflagmega_oplib.so the multi-program DSP library (program i = the i-th `program` line of the manifest),
OUT/oplib.txt the manifest: program <id> <ggml op> <types> <ne...> <eps|-> <dir> then, in launch order,
    arg <name> <kind> <bytes|-> [<rdata file>]
kinds: x/z/t/ids/w/y the op's tensors (y = dst; x, t = src0; z, ids = src1; MUL_MAT: w = src0, x = src1),
g an all-ones RMS weight (provider-made), rdata (filled from the file) / scratch program pools,
OUT/refused.txt the cases not built, one line each with the reason.

The library is built with FTT_HEXAGON_OPLIB_STAGE_WEIGHTS (src0 of MUL_MAT / GET_ROWS is read as GGUF bytes on every
launch and never rewritten; q8_0_hvx.h) and with its own expf (oplib_libm.cpp: the DSP libc's expf returns 1.70141
for x > 88.03)."""
import argparse, json, re, shutil, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.artifacts import write_artifact
from flagmega.importer.checkpoint import MemoryCheckpoint
from flagmega.codegen.cpp.build import build_hexagon_program_library, hexagon_toolchain

HERE = Path(__file__).resolve().parent
QB = {"Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256), "Q8_0": (34, 32)}
GGML_T = {"Q4_K": "q4_K", "Q5_K": "q5_K", "Q6_K": "q6_K", "Q8_0": "q8_0", "F32": "f32", "F16": "f16", "BF16": "bf16"}
OPLIB_DEFINES = ("FTT_HEXAGON_OPLIB_STAGE_WEIGHTS", "FTT_HEXAGON_LIBRARY_POWER_VOTE")
MAX_GEMV_ROWS = 64  # activation rows (ggml n) of the HVX int16_block32 row forms (q8_0_rows_m / kq_rows_m)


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


def softmax(ne0, rows, out):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t = ir.tensor_type("float32", [rows, ne0])
    x = b.var("x", t, id="x")
    y = b.call("nn.softmax", [x], t, id="y", attrs={"axis": -1})
    b.function("main", [x], [y]); compile_module(b, out)


def get_rows(dt, V, D, n, out):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    attrs = {"padding_idx": None}
    if dt in ("F32", "F16", "BF16"):
        tt = ir.tensor_type({"F32": "float32", "F16": "float16", "BF16": "bfloat16"}[dt], [V, D])
        yt = ir.tensor_type({"F32": "float32", "F16": "float16", "BF16": "bfloat16"}[dt], [n, D])
        if dt != "F32":
            raise ValueError(f"nn.embedding of a {dt} table returns {dt} rows; ggml GET_ROWS returns f32")
    else:
        bb, bk = QB[dt]; tt = ir.tensor_type("uint8", [V, D // bk * bb])
        attrs.update(weight_encoding=dt, output_data_type="float32")
        yt = ir.tensor_type("float32", [n, D])
    ids = b.var("ids", ir.tensor_type("int32", [n]), id="ids"); t = b.var("t", tt, id="t")
    y = b.call("nn.embedding", [ids, t], yt, id="y", attrs=attrs)
    b.function("main", [t, ids], [y]); compile_module(b, out)  # ggml order: src0 = table, src1 = ids


def mul_mat(dt, N, K, M, out):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    bb, bk = QB[dt]
    if K % bk:
        raise ValueError(f"k={K} is not a multiple of the {dt} block ({bk})")
    if M > MAX_GEMV_ROWS:
        raise ValueError(f"n={M} > {MAX_GEMV_ROWS}: the HMX product (fp16_hmx) lays the weight out in place; "
                         "no op-library staging for it yet")
    x = b.var("x", ir.tensor_type("float32", [M, K]), id="x")
    w = b.var("w", ir.tensor_type("uint8", [N, K // bk * bb]), id="w")
    st = ir.tensor_type("float32", [(N + 127) // 128, (K + 127) // 128])
    s = b.call("builtin.splat_const", [], st, id="s", attrs={"value": 1.0})
    y = b.call("math.block_scaled_matmul", [x, w, s], ir.tensor_type("float32", [M, N]), id="y",
               attrs=dict(weight_block_n=128, weight_block_k=128, weight_encoding=dt, output_data_type="float32",
                          activation_quantization="int16_block32"))
    b.function("main", [w, x], [y]); compile_module(b, out)  # ggml order: src0 = weight, src1 = activations


def nel(ne):
    n = 1
    for v in ne:
        n *= v
    return n


# (ggml op, types, ne (dst/src0 as ggml prints them), eps, case string, builder)
PROGRAMS = []
REFUSED = []  # (case, reason)


def add(op, types, ne, eps, case, build):
    PROGRAMS.append((op, types, tuple(ne), eps, case, build))


# RMS_NORM f32, v=0, inplace=0 (test-backend-ops: eps 0, 1e-6, 1e-4, 0.1, 10 on {n,5,4,3}; 1e-6 on {n,3,2,1} and two
# 65536-row shapes). The ggml op has no weight: g = ones.
for n in (64, 1025, 33, 132, 260):
    for eps in (0.0, 1e-6, 1e-4, 1e-1, 10.0):
        add("RMS_NORM", "f32", (n, 5, 4, 3), eps, f"RMS_NORM(type=f32,ne=[{n},5,4,3],v=0,eps={eps:f},inplace=0)",
            lambda o, n=n, eps=eps: rms(n, 60, eps, o))
for n in (1, 127, 129, 511, 513, 2816, 4096, 16385):
    add("RMS_NORM", "f32", (n, 3, 2, 1), 1e-6, f"RMS_NORM(type=f32,ne=[{n},3,2,1],v=0,eps=0.000001,inplace=0)",
        lambda o, n=n: rms(n, 6, 1e-6, o))
for ne in ((4, 1, 65536, 1), (4, 1, 1, 65536)):
    add("RMS_NORM", "f32", ne, 1e-6, f"RMS_NORM(type=f32,ne=[{','.join(map(str, ne))}],v=0,eps=0.000001,inplace=0)",
        lambda o: rms(4, 65536, 1e-6, o))
REFUSED.append(("RMS_NORM(...,inplace=1)", "in place (dst = src0): the provider passes one buffer twice; not built"))

for ne in ((128, 2, 2, 2), (5, 7, 11, 13)):
    add("UNARY_SILU", "f32", ne, None, f"SILU(type=f32,ne_a=[{','.join(map(str, ne))}],v=0)",
        lambda o, n=nel(ne): elementwise("math.silu", n, o))

for ne in ((1, 1, 8, 1), (10, 5, 1, 1), (10, 5, 4, 1), (10, 5, 4, 3), (1, 1, 320, 320), (640, 1, 1, 1), (1280, 1, 1, 1),
           (1280, 16, 16, 1), (16, 16, 1280, 1), (64, 262144, 1, 1)):
    for op, mop in (("ADD", "math.add"), ("MUL", "math.mul")):
        add(op, "f32,f32", ne, None, f"{op}(type=f32,ne=[{','.join(map(str, ne))}],nr=[1,1,1,1],nf=1,perm1=0,src_overlap=0)",
            lambda o, n=nel(ne), mop=mop: elementwise(mop, n, o))
REFUSED.append(("ADD/MUL(type=f32,ne=[16,5,4,3],nr=[1,1,1,1],nf=16,...)", "nf=16 fuses 16 operands into one node; not 1:1"))

for dt in ("F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16", "BF16"):
    add("GET_ROWS", GGML_T[dt].lower() + ",i32", (256, 5, 4), None,
        f"GET_ROWS(type={GGML_T[dt]},n=256,m=5,r=4,be1=1,be2=1,v=0,vs0=0,offset_cols=0)",
        lambda o, dt=dt: get_rows(dt, 5, 256, 4, o))
add("GET_ROWS", "f32,i32", (1, 8, 2), None, "GET_ROWS(type=f32,n=1,m=8,r=2,be1=1,be2=1,v=0,vs0=0,offset_cols=0)",
    lambda o: get_rows("F32", 8, 1, 2, o))

for case in (HERE / "oplib_cases" / "softmax.txt").read_text().split():
    m = re.match(r"SOFT_MAX\(type=f32,ne=\[(\d+),(\d+),1,1\]", case)
    ne0, rows = int(m[1]), int(m[2])
    add("SOFT_MAX", "f32", (ne0, rows, 1, 1), None, case, lambda o, ne0=ne0, rows=rows: softmax(ne0, rows, o))

for case in (HERE / "oplib_cases" / "mul_mat.txt").read_text().split():
    m = re.match(r"MUL_MAT\(type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+),", case)
    ta, N, M, K = m[1], int(m[2]), int(m[3]), int(m[4])
    dt = {"q4_K": "Q4_K", "q8_0": "Q8_0"}[ta]
    add("MUL_MAT", ta.lower() + ",f32", (N, M, K), None, case, lambda o, dt=dt, N=N, K=K, M=M: mul_mat(dt, N, K, M, o))


REFUSED += [
    ("SOFT_MAX(...,scale=0.100000,...) / mask=1 / sinks=1 / max_bias>0", "nn.softmax has no scale, mask, sinks or ALiBi"),
    ("SCALE(type=f32,...)", "no 1:1 FlagMega kernel (x * s + b would be math.mul + math.add with splat constants)"),
    ("ROPE(...)", "nn.rope takes precomputed cos/sin tables; ggml ROPE takes i32 positions + freq_base/freq_scale/ext "
                  "params (YaRN): needs a table step in the provider or a new kernel"),
    ("MUL_MAT(...,src1=[0,1]) / weights=1 / scale_gran>0 / bs or nr != [1,1] / per != [0,1,2,3]",
     "non-contiguous src1, broadcast, permuted or extra-scale variants: not built"),
    ("MUL_MAT(type_a=q4_K|q8_0, type_b=f16|bf16|q8_0...)", "only f32 activations are built"),
    ("GET_ROWS(be1>1 or be2>1 / v=1 / vs0=1 / offset_cols>0)", "batched / view cases: not built"),
    ("GET_ROWS(type=q4_0,q4_1,q5_0,q5_1,q2_K,q3_K,iq*,tq*,mxfp4,nvfp4,f8_e4m3,q1_0,q2_0,i32)",
     "nn.embedding encodings are Q4_K/Q5_K/Q6_K/Q8_0 (+ float tables)"),
]


def build_one(i, d):
    op, types, ne, eps, case, build = PROGRAMS[i]
    shutil.rmtree(d, ignore_errors=True)
    try:
        build(d)
        return None
    except Exception as e:  # report, keep going: the library holds what compiles
        return f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"


def libm_objects(out):
    """The op library's expf: the toolchain libc's expf object renamed, and oplib_libm.cpp in front of it."""
    tc = hexagon_toolchain("hexagon-v73")
    bin_dir = Path(tc.compiler).parent
    pic = bin_dir.parent / "target" / "hexagon" / "lib" / "v73" / "G0" / "pic"
    work = out / "libm"; work.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(bin_dir / "llvm-ar"), "x", str(pic / "libc.a"), "expf.o"], cwd=work, check=True)
    renamed = work / "libc_expf_renamed.o"
    subprocess.run([str(bin_dir / "hexagon-llvm-objcopy"), "--redefine-sym", "expf=ftt_oplib_libc_expf",
                    "--redefine-sym", "h_expf=ftt_oplib_libc_h_expf", str(work / "expf.o"), str(renamed)], check=True)
    shim = work / "oplib_libm.o"
    subprocess.run([str(tc.compiler), *tc.target_flags, "-O2", "-fPIC", "-fno-builtin", "-c",
                    str(HERE / "oplib_libm.cpp"), "-o", str(shim)], check=True)
    return (shim, renamed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", default=None, help="regex on the case string")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    chosen = [i for i, p in enumerate(PROGRAMS) if not args.only or re.search(args.only, p[4])]
    with ProcessPoolExecutor(args.jobs) as pool:
        errors = dict(zip(chosen, pool.map(build_one, chosen, [out / f"p{i}" for i in chosen])))
    lines, sources, refused = [], [], list(REFUSED)
    for i in chosen:
        op, types, ne, eps, case, _ = PROGRAMS[i]
        if errors[i]:
            refused.append((case, errors[i])); continue
        d = out / f"p{i}"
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
        print(f"p{i} -> program {pid}: {case} args={a['signature']}", flush=True)
    (out / "oplib.txt").write_text("\n".join(lines) + "\n")
    (out / "refused.txt").write_text("".join(f"{c}\t{r}\n" for c, r in refused))
    print(len(sources), "programs,", len(refused), "refused lines", flush=True)
    lib = build_hexagon_program_library(sources, out / "libflagmega_oplib.so", target="hexagon-v73", defines=OPLIB_DEFINES,
                                        extra_objects=libm_objects(out))
    print("LIBRARY", lib, len(sources), "programs")


if __name__ == "__main__":
    main()
