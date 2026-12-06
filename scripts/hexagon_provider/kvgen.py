# A/B 2 prototype: KV cache in llama.cpp's layout. FlagMega's paged layout is
#   [physical block][layer][K/V][cell % 256][kv_head][dim]          (block stride Layers*2*256*1024 FP16)
# llama.cpp's per-layer K and V tensors are [cell][kv_head*dim]; with an identity block table that is
#   [layer][K/V][physical block][cell % 256][kv_head][dim]          (block stride 256*1024, V at + Blocks*256*1024)
# Same buffer size. Rewrites the generated sources' three address forms; the header (attention_geometry) switches
# on FTT_KV_LLAMA_LAYOUT, defined at the top of each source.     kvgen.py SRC DST   (parts s0..s2)
import re, sys, shutil
from pathlib import Path
src, dst = sys.argv[1:3]
for i in range(3):
    d = Path(f"{dst}-s{i}")
    if d.exists():
        shutil.rmtree(d)
    for p in sorted(Path(f"{src}-s{i}").glob("*/generated_kernels.cpp")):
        t = p.read_text()
        g = re.search(r"attention_geometry<256, 256, 4,\s*(\d+), (\d+), (\d+)>", t)
        layers, blocks = int(g.group(1)), int(g.group(2))
        blk = 256 * 1024
        # 1) direct stores/loads of the new token's K/V row
        pat1 = re.compile(r"\(\((\w+) \* (\d+)LL\) \+ \((\w+) \* 524288LL\)\) \+ \(([01])LL \* 262144LL\)\)")
        def s1(m):
            assert int(m.group(2)) == layers * 2 * blk, (p, m.group(0))
            return f"(({m.group(1)} * {blk}LL) + ({m.group(3)} * {2 * blocks * blk}LL)) + ({m.group(4)}LL * {blocks * blk}LL))"
        t, n1 = pat1.subn(s1, t)
        # 2) scalar fallback key/value bases
        pat2 = re.compile(r"\(\(\(\(physical_block \* (\d+)LL\s*\+ attention_layer_id\) \* 2LL\)\s*\* 256LL")
        def s2(m):
            assert int(m.group(1)) == layers
            return f"((((attention_layer_id * 2LL) * {blocks}LL + physical_block)\n                      * 256LL"
        t, n2 = pat2.subn(s2, t)
        t, n3 = re.subn(r"\+ 256LL \* 4LL\s*\* 256LL;", f"+ {blocks}LL * 256LL * 4LL * 256LL;", t)
        k = n3  # one copy per attention function variant (mixed-quant builds have several)
        assert k >= 1 and (n1, n2, n3) == (7 * k, 2 * k, k), (p, n1, n2, n3)
        t = "#define FTT_KV_LLAMA_LAYOUT 1\n" + t
        q = d / p.parent.name / p.name
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(t)
    print(f"s{i}: layers {layers}, blocks {blocks}: ok")
