# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Split a Hexagon program's weight image (rdata) into chunks that a ggml host allocates separately.

FlagMega lays a program's weights out as one image behind one launch argument. Under llama.cpp the weights belong to
ggml buffers, and one buffer of a whole part does not fit the DSP's 32-bit address space, so the generated source is
rewritten: every ``rdata + constant`` reference that falls outside the head region goes through ``ftt_rdata_chunk[k]``,
one launch argument per chunk after the program's own arguments.

The library carries its chunk table. ``export.ggml_hexagon`` copies it into the manifest, and the runtime
(``fmr_manifest_check_library``) refuses a manifest with other chunks.
"""

from __future__ import annotations

import re


def chunks_of(entries, max_chunk_bytes=0):
    """``([(lo, hi), ...], total)`` for the rdata ``entries`` ``(offset, nbytes, GGUF tensor name or None)``: cuts at
    every layer start (or coalesces adjacent layers within max_chunk_bytes when > 0), the end of the last layer,
    both ends of every non-layer weight (output_norm, token_embd: each its own chunk, since another ggml context
    may hold it), and the padded end. A chunk without a weight holds only FlagMega's derived constants and stays
    the provider's; weight chunks are allocated by ggml."""
    layers, cuts, total = {}, {0}, 0
    for o, n, name in entries:
        total = max(total, o + n)
        m = re.match(r"blk\.(\d+)\.", name or "")
        if m:
            lo, hi = layers.get(int(m.group(1)), (1 << 62, 0))
            layers[int(m.group(1))] = (min(lo, o), max(hi, o + n))
        elif name:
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
    if any(o == 0 and name for o, _, name in entries):
        chunks.insert(0, (0, 0))
    return chunks, total

# 64-bit words, little endian on Hexagon: magic, n, lo_0, hi_0, ..., then ~(sum of the words before it). Mirrors
# FMR_CHUNK_TABLE_MAGIC (runtime/native/flagmega_rt_manifest.c) and export.ggml_hexagon.library_chunks.
TABLE_MAGIC = 0x314B4E5548434D46  # "FMCHUNK1"
TABLE_SYMBOL = "flagmega_rdata_chunk_table"

def chunk_table(chunks):
    if not 0 < len(chunks) <= 4096:  # FMR_CHUNK_TABLE_MAX: a longer table would read as none (an unchecked library)
        raise ValueError(f"{len(chunks)} chunks: the chunk table holds 1 to 4096")
    words = [TABLE_MAGIC, len(chunks)] + [v for c in chunks for v in c]
    words.append(~sum(words) & (1 << 64) - 1)
    return ("// The rdata chunks this library's code addresses (flagmega.export.hexagon_chunks): checked against the manifest at load.\n"
            f'extern "C" __attribute__((weak, used, visibility("default"))) const unsigned long long {TABLE_SYMBOL}'
            f"[{len(words)}] = {{{', '.join(f'{w}ULL' for w in words)}}};\n")

def add_table(text, chunks):
    if TABLE_SYMBOL in text:
        raise ValueError("the source carries a chunk table already")
    return text + "\n" + chunk_table(chunks)

SIZE = {"float": 4, "unsigned char": 1}
REF = re.compile(r"reinterpret_cast<(float|unsigned char) \*>\(rdata\)(?: \+ (\d+)LL)?")  # no offset: byte 0

def report_finished_chunks(text):
    """Call ``ftt_hexagon_chunk_done`` behind the last call of the entry that reads each chunk (its last chunks excepted:
    the program's end frees them). A chained library then maps the next program's weights in their place early
    (ftt/arch/hexagon/map_window.h)."""
    lines = text.split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("FTT_GLOBAL void flagmega_main("))
    end = next(i for i in range(first, len(lines)) if lines[i] == "}")
    last = {}
    for i in range(first, end):
        for k in re.findall(r"ftt_rdata_chunk\[(\d+)\]", lines[i]):
            last[int(k)] = i
    final = max(last.values(), default=0)
    for k, i in sorted(last.items(), key=lambda item: -item[1]):
        if i != final:
            lines.insert(i + 1, f"    if (ftt_hexagon_chunk_done) ftt_hexagon_chunk_done(ftt_rdata_chunk[{k}]);")
    at = next(i for i, line in enumerate(lines) if line.startswith("static unsigned char *ftt_rdata_chunk["))
    lines.insert(at, 'extern "C" __attribute__((weak)) void ftt_hexagon_chunk_done(const void *base);')
    return "\n".join(lines)


def transform(text, chunks, emit_table=True, report_chunks=False):
    """``(rewritten source, number of rdata references)``. ``report_chunks``: see ``report_finished_chunks``."""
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
        raise ValueError(f"unsupported rdata address forms ({len(bad)}), e.g. {bad[:3]}")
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
    if report_chunks:
        text = report_finished_chunks(text)
    return (add_table(text, chunks) if emit_table else text), nref
