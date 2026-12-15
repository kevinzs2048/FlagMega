# Per-layer rdata chunks (A/B prototype): rewrite FlagMega generated sources so every `rdata + const` reference that
# falls in a layer (or the tail) region goes through ftt_rdata_chunk[k] (one launch argument per chunk, after the
# program's original arguments). `rdata` itself keeps only the head region [0, first layer). Chunk rule = provider's
# (flagos-hexagon.cpp rdata_chunks): head, one chunk per layer [lo_l, lo_{l+1}), last layer [lo, hi), tail [hi, total).
#   chunkgen.py SRC_PREFIX DST_PREFIX RELOC_PREFIX [PARTS]   e.g. det/v73 det/ck det/reloc  (parts s0..s<PARTS-1>, 3)
#   (RELOC_PREFIX-s<i>.txt: "offset nbytes name|-" per rdata entry; build_ggml.py writes it from the v5 declarations)
#   chunkgen.py table CHUNKS.txt SRC_DIR...           add the table below to sources chunked before it existed
# The library built from DST_PREFIX-s<i> takes exactly these chunks, and carries them: every source gets
# flagmega_rdata_chunk_table (chunk_table below). export.ggml_hexagon writes the library's table into the manifest,
# and FlagMega's runtime (fmr_manifest_check_library, the provider's library check) refuses a manifest with other
# chunks. chunks-s<i>.txt is the same list for reading.
import re, sys, shutil
from pathlib import Path

def chunks_of(reloc, max_chunk_bytes=0):
    """The chunk manifest (written to chunks-s<i>.txt, read by the provider as <part>/assets/chunks.txt): cuts at
    every layer start (or coalesces adjacent layers within max_chunk_bytes when > 0), the end of the last layer,
    both ends of every non-layer weight (output_norm, token_embd: each its own chunk, since another ggml context
    may hold it), and the padded end. A chunk without a weight holds only FlagMega's derived constants and stays
    the provider's; weight chunks are allocated by ggml."""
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
    if spans:
        if max_chunk_bytes and max_chunk_bytes > 0:
            fixed = sorted(cuts)
            cur_lo = None
            for lo, hi in spans:
                if cur_lo is None:
                    cuts.add(lo)
                    cur_lo = lo
                elif hi - cur_lo > max_chunk_bytes or any(cur_lo < c < hi for c in fixed):
                    cuts.add(lo)
                    cur_lo = lo
            cuts |= {spans[-1][1], total}
        else:
            cuts |= {lo for lo, _ in spans} | {spans[-1][1], total}
    else:
        cuts.add(total)
    cuts = sorted(c for c in cuts if c <= total)
    chunks = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    # The head (the programs' rdata argument) holds no weight: empty when a weight starts the image (a prefix
    # part's token_embd); every reference then goes through a chunk argument.
    if any(int(o) == 0 and name != "-" for o, _, name in ents):
        chunks.insert(0, (0, 0))
    return chunks, total

# 64-bit words, little endian on Hexagon: magic, n, lo_0, hi_0, ..., then ~(sum of the words before it). Mirrors
# FMR_CHUNK_TABLE_MAGIC (runtime/native/flagmega_rt_manifest.c) and export.ggml_hexagon.library_chunks.
TABLE_MAGIC = 0x314B4E5548434D46  # "FMCHUNK1"
TABLE_SYMBOL = "flagmega_rdata_chunk_table"

def chunk_table(chunks):
    if not 0 < len(chunks) <= 4096:  # FMR_CHUNK_TABLE_MAX: a longer table would read as none (an unchecked library)
        raise SystemExit(f"{len(chunks)} chunks: the chunk table holds 1 to 4096")
    words = [TABLE_MAGIC, len(chunks)] + [v for c in chunks for v in c]
    words.append(~sum(words) & (1 << 64) - 1)
    return ("// The rdata chunks this library's code addresses (chunkgen): checked against the manifest at load.\n"
            f'extern "C" __attribute__((weak, used, visibility("default"))) const unsigned long long {TABLE_SYMBOL}'
            f"[{len(words)}] = {{{', '.join(f'{w}ULL' for w in words)}}};\n")

def add_table(text, chunks):
    if TABLE_SYMBOL in text:
        raise SystemExit("the source carries a chunk table already")
    return text + "\n" + chunk_table(chunks)

SIZE = {"float": 4, "unsigned char": 1}
REF = re.compile(r"reinterpret_cast<(float|unsigned char) \*>\(rdata\)(?: \+ (\d+)LL)?")  # no offset: byte 0

def transform(text, chunks, emit_table=True):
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
    if "ftt_hexagon_panel_region_count" not in text:
        decl_anchor = 'extern "C" __attribute__((weak)) uintptr_t ftt_hexagon_panel_base = 0;\n'
        decl_add = (
            '#ifndef FTT_HEXAGON_PANEL_REGION_DEFINED\n'
            '#define FTT_HEXAGON_PANEL_REGION_DEFINED\n'
            'struct ftt_hexagon_panel_region { uintptr_t base; uintptr_t end; unsigned int tag; };\n'
            '#endif\n'
            'extern "C" __attribute__((weak)) ftt_hexagon_panel_region ftt_hexagon_panel_regions[16] = {};\n'
            'extern "C" __attribute__((weak)) unsigned int ftt_hexagon_panel_region_count = 0;\n'
        )
        assert text.count(decl_anchor) == 1, decl_anchor
        text = text.replace(decl_anchor, decl_anchor + decl_add, 1)
        assign_anchor = "    ftt_hexagon_panel_base = seg_base;\n"
        assign_add = (
            "    {\n"
            "        unsigned int nreg = 0;\n"
            f"        for (unsigned int i = 0; i < {total_args}u && nreg < 16u; ++i) {{\n"
            "            if (delayed_base[i] != nullptr && delayed_len[i] > 0u) {\n"
            "                int rfd = 0; unsigned long long roff = 0;\n"
            "                __builtin_memcpy(&rfd, in + 4 + 16 * i, 4);\n"
            "                __builtin_memcpy(&roff, in + 12 + 16 * i, 8);\n"
            "                unsigned int rth = static_cast<unsigned int>(roff >> 32);\n"
            "                unsigned int rtag = rth ? (static_cast<unsigned int>(rfd) ^ (rth * 2654435761u)) : static_cast<unsigned int>(rfd);\n"
            "                uintptr_t rb = reinterpret_cast<uintptr_t>(delayed_base[i]);\n"
            "                ftt_hexagon_panel_regions[nreg++] = {rb, rb + static_cast<uintptr_t>(delayed_len[i]), rtag};\n"
            "            }\n"
            "        }\n"
            "        ftt_hexagon_panel_region_count = nreg;\n"
            "    }\n"
        )
        assert text.count(assign_anchor) == 1, assign_anchor
        text = text.replace(assign_anchor, assign_anchor + assign_add, 1)
    return (add_table(text, chunks) if emit_table else text), nref

def read_chunks(path):
    chunks = [tuple(int(v) for v in line.split()) for line in open(path) if line.strip()]
    assert chunks and chunks[0][0] == 0 and all(a[1] == b[0] for a, b in zip(chunks, chunks[1:])), path
    return chunks

def main(argv=None):
    argv = sys.argv if argv is None else argv
    if argv[1] == "table":
        chunks = read_chunks(argv[2])
        for d in argv[3:]:
            for p in sorted(Path(d).glob("*/generated_kernels.cpp")):
                text = p.read_text()
                # The table must describe the chunks this source was rewritten for: as many chunk arguments.
                m = re.search(r"static unsigned char \*ftt_rdata_chunk\[(\d+)\];", text)
                if m is None or int(m.group(1)) != len(chunks) - 1:
                    raise SystemExit(f"{p}: chunked for {m and int(m.group(1)) + 1} chunks, {argv[2]} has {len(chunks)}")
                p.write_text(add_table(text, chunks))
                print(f"  {p}: {len(chunks)} chunks")
        return

    src, dst, rel = argv[1:4]
    for i in range(int(argv[4]) if len(argv) > 4 else 3):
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


if __name__ == "__main__":
    main()
