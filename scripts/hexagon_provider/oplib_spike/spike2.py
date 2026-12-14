import sys, time
from pathlib import Path
from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.artifacts import write_artifact
from flagmega.importer.checkpoint import MemoryCheckpoint

enc, mode, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])   # enc Q4_K|Q8_0 ; mode var|weight
N, K, rows = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
bb, bk = {"Q4_K": (144, 256), "Q8_0": (34, 32)}[enc]
b = ir.IRBuilder(dialect="high_level", stage="imported")
xt = ir.tensor_type("float32", [rows, K]); wt = ir.tensor_type("uint8", [N, K // bk * bb])
x = b.var("x", xt, id="x")
if mode == "var":
    w = b.var("w", wt, id="w")
else:
    w = b.weight("w", wt, key="w", source="mem", id="w")
st = ir.tensor_type("float32", [(N + 127) // 128, (K + 127) // 128])
s = b.call("builtin.splat_const", [], st, id="s", attrs={"value": 1.0})
yt = ir.tensor_type("float32", [rows, N])
y = b.call("math.block_scaled_matmul", [x, w, s], yt, id="y",
           attrs=dict(weight_block_n=128, weight_block_k=128, weight_encoding=enc, output_data_type="float32",
                      activation_quantization="int16_block32" if rows == 1 else "fp16_hmx"))
params = [x, w] if mode == "var" else [x]
b.function("main", params, [y])
m = b.build(entry="main")
ir.emit_module(m, str(out) + ".imported.py")
c = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(m).module
ir.emit_module(c, str(out) + ".compiled.py")
write_artifact(c, out, target="hexagon-v73", checkpoint=MemoryCheckpoint({}, {}), emit_executable=True, codegen_backend="cpp")
print("artifact", out, sorted(p.name for p in out.iterdir()))
