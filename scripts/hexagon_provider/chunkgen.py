# Per-layer rdata chunks (A/B prototype): rewrite FlagMega generated sources so every `rdata + const` reference that
# falls in a layer (or the tail) region goes through ftt_rdata_chunk[k] (one launch argument per chunk, after the
# program's original arguments). `rdata` itself keeps only the head region [0, first layer). Chunk rule = provider's
# (flagos-hexagon.cpp rdata_chunks): head, one chunk per layer [lo_l, lo_{l+1}), last layer [lo, hi), tail [hi, total).
#   chunkgen.py SRC_PREFIX DST_PREFIX RELOC_PREFIX     e.g. det/v73 det/ck det/reloc  (parts s0..s2)
# The library built from DST_PREFIX-s<i> takes exactly these chunks: copy chunks-s<i>.txt beside it as chunks.txt
# (<lib dir>/prefill<N>-s<i>/chunks.txt); export.ggml_hexagon writes that list into the manifest.
import re, sys, shutil
from pathlib import Path

def chunks_of(reloc):
    """The chunk manifest (written to chunks-s<i>.txt, read by the provider as <part>/assets/chunks.txt): cuts at
    every layer start, the end of the last layer, both ends of every non-layer weight (output_norm, token_embd: each
    its own chunk, since another ggml context may hold it), and the padded end. A chunk without a weight holds only
    FlagMega's derived constants and stays the provider's; weight chunks are allocated by ggml."""
    ents = [l.split() for l in open(reloc)]
    layers, cuts, total = {}, {0}, 0
    for o, n, name in ents:
        o, n = int(o), int(n)
        total = max(total, o + n)
        m = re.match(r"blk\.(\d+)\.", name)
        if m:
            lo, hi = layers.get(int(m.group(1)), (1 << 62, 0))
            layers[int(m.group(1))] = (min(lo, o), max(hi, o + n))
        elif name != "-":
            cuts |= {o, o + n}
    total = (total + 4095) & ~4095
    spans = sorted(layers.values())
    cuts |= {lo for lo, _ in spans} | {spans[-1][1], total}
    cuts = sorted(c for c in cuts if c <= total)
    chunks = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    # The head (the programs' rdata argument) holds no weight: empty when a weight starts the image (a prefix
    # part's token_embd); every reference then goes through a chunk argument.
    if any(int(o) == 0 and name != "-" for o, _, name in ents):
        chunks.insert(0, (0, 0))
    return chunks, total

SIZE = {"float": 4, "unsigned char": 1}
REF = re.compile(r"reinterpret_cast<(float|unsigned char) \*>\(rdata\)(?: \+ (\d+)LL)?")  # no offset: byte 0

def transform(text, chunks):
    nch = len(chunks) - 1  # chunks after the head
    def sub(m):
        t, n = m.group(1), int(m.group(2) or 0)
        b = n * SIZE[t]
        k = next(i for i, (lo, hi) in enumerate(chunks) if lo <= b < hi)
        if k == 0:
            return m.group(0)
        off = b - chunks[k][0]
        assert off % SIZE[t] == 0
        return f"reinterpret_cast<{t} *>(ftt_rdata_chunk[{k - 1}] + {off}LL)"
    text, nref = REF.subn(sub, text)
    # Any other address arithmetic on rdata (another cast type, a runtime offset, indexing) would still point into
    # the head chunk: refuse the source rather than emit a library that reads the wrong bytes.
    bad = []
    for m in re.finditer(r"reinterpret_cast<([^>]*?) ?\*>\(rdata\)\s*\+\s*(\d+)LL", text):
        if m.group(1) not in SIZE or int(m.group(2)) * SIZE[m.group(1)] >= chunks[0][1]:
            bad.append(m.group(0))
    bad += [m.group(0) for m in re.finditer(r"reinterpret_cast<[^>]*\*>\(rdata\)\s*\+\s*[^\d\s]\S*", text)]
    bad += [m.group(0) for m in re.finditer(r"(?<![\w>])rdata\s*[+\[]", text)]
    if chunks[0][1] == 0:  # an empty head: nothing may still address rdata itself
        bad += [m.group(0) for m in re.finditer(r"\(rdata\)", text)]
    if bad:
        raise SystemExit(f"unsupported rdata address forms ({len(bad)}), e.g. {bad[:3]}")
    head = "#include <ftt/arch/hexagon/pool.h>\n"
    assert text.count(head) >= 1
    text = text.replace(head, head + f"static unsigned char *ftt_rdata_chunk[{nch}];\n", 1)
    base = int(re.search(r"if \(count != (\d+)u \|\|", text).group(1))
    total_args = base + nch
    for old, new in [(f"if (count != {base}u ||", f"if (count != {total_args}u ||"),
                     (f"void *arguments[{base}];", f"void *arguments[{total_args}];"),
                     (f"int mapped[{base}];", f"int mapped[{total_args}];"),
                     (f"void *delayed_base[{base}] = {{}};", f"void *delayed_base[{total_args}] = {{}};"),
                     (f"unsigned int delayed_len[{base}] = {{}};", f"unsigned int delayed_len[{total_args}] = {{}};"),
                     ("    ftt_hexagon_panel_tag = seg_tag;\n",
                      f"    for (unsigned int k = 0; k < {nch}u; ++k) ftt_rdata_chunk[k] = static_cast<unsigned char *>(arguments[{base} + k]);\n"
                      "    ftt_hexagon_panel_tag = seg_tag;\n"),
                     (f"extern \"C\" int flagmega_argument_count() {{ return {base}; }}",
                      f"extern \"C\" int flagmega_argument_count() {{ return {total_args}; }}")]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text, nref

src, dst, rel = sys.argv[1:4]
for i in range(3):
    chunks, total = chunks_of(f"{rel}-s{i}.txt")
    with open(f"chunks-s{i}.txt", "w") as f:
        f.writelines(f"{lo} {hi}\n" for lo, hi in chunks)
    print(f"s{i}: {len(chunks)} chunks, total {total}:", " ".join(f"{(hi - lo) / 2**20:.1f}" for lo, hi in chunks))
    d = Path(f"{dst}-s{i}")
    if d.exists():
        shutil.rmtree(d)
    for p in sorted(Path(f"{src}-s{i}").glob("*/generated_kernels.cpp")):
        t, n = transform(p.read_text(), chunks)
        q = d / p.parent.name / p.name
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(t)
        print(f"  {p.parent.name}: {n} rdata refs rewritten or kept")
