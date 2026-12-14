import sys
from pathlib import Path
from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.artifacts import write_artifact
from flagmega.importer.checkpoint import MemoryCheckpoint
# GET_ROWS: table [V, D] dtype (f32 | Q8_0/Q4_K uint8), ids int32 [n]
dt, V, D, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
b = ir.IRBuilder(dialect="high_level", stage="imported")
attrs = {"padding_idx": None}
if dt == "f32":
    tt = ir.tensor_type("float32", [V, D])
else:
    bb, bk = {"Q4_K": (144, 256), "Q8_0": (34, 32)}[dt]
    tt = ir.tensor_type("uint8", [V, D // bk * bb]); attrs = {"padding_idx": None, "weight_encoding": dt, "output_data_type": "float32"}
ids = b.var("ids", ir.tensor_type("int32", [n]), id="ids")
t = b.var("t", tt, id="t")
y = b.call("nn.embedding", [ids, t], ir.tensor_type("float32", [n, D]), id="y", attrs=attrs)
b.function("main", [ids, t], [y])
m = b.build(entry="main")
c = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(m).module
write_artifact(c, out, target="hexagon-v73", checkpoint=MemoryCheckpoint({}, {}), emit_executable=True, codegen_backend="cpp")
print("artifact", out, sorted(p.name for p in out.iterdir()))
