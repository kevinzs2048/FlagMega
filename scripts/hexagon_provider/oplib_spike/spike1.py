import sys, traceback, time
from pathlib import Path
from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.artifacts import write_artifact
from flagmega.importer.checkpoint import MemoryCheckpoint

def mod_silu(rows, n):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t = ir.tensor_type("float32", [rows, n])
    x = b.var("x", t, id="x")
    y = b.call("math.silu", [x], t, id="y")
    b.function("main", [x], [y])
    return b.build(entry="main")

def mod_add(rows, n, op="math.add"):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t = ir.tensor_type("float32", [rows, n])
    x = b.var("x", t, id="x"); z = b.var("z", t, id="z")
    y = b.call(op, [x, z], t, id="y")
    b.function("main", [x, z], [y])
    return b.build(entry="main")

def mod_rms(rows, n, profile):
    b = ir.IRBuilder(dialect="high_level", stage="imported")
    t = ir.tensor_type("float32", [rows, n])
    w = ir.tensor_type("float32", [n])
    x = b.var("x", t, id="x"); g = b.var("g", w, id="g")
    attrs = {"epsilon": 1e-6, "weight_bias": 0.0}
    if profile: attrs.update(compute_profile=profile)
    y = b.call("nn.rms_norm", [x, g], t, id="y", attrs=attrs)
    b.function("main", [x, g], [y])
    return b.build(entry="main")

NE0 = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "ck" else 2560
which = sys.argv[1]; out = Path(sys.argv[2])
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 4
m = {"silu": lambda: mod_silu(rows, NE0), "add": lambda: mod_add(rows, NE0), "mul": lambda: mod_add(rows, NE0, "math.mul"),
     "rms": lambda: mod_rms(rows, NE0, None), "rmsg": lambda: mod_rms(rows, NE0, "ggml_f32_v1")}[which]()
ir.emit_module(m, str(out) + ".imported.py")
t0 = time.time()
c = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(m).module
print("compiled", time.time() - t0)
ir.emit_module(c, str(out) + ".compiled.py")
write_artifact(c, out, target="hexagon-v73", checkpoint=MemoryCheckpoint({}, {}) if sys.argv[-1]=="ck" else None, emit_executable=True, codegen_backend="cpp")
print("artifact", out, sorted(p.name for p in out.iterdir()))
