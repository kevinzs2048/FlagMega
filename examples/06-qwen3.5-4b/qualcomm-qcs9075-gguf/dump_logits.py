# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Board: FlagMega next-token logits of a token file, one decode step per token from an empty context (the same
schedule as llama.cpp's dumplogits with PREFILL 0).

    python dump_logits.py BUILD TOKENS.txt OUT.npy [--count N]

TOKENS.txt: whitespace-separated token ids (llama-tokenize --ids output, brackets and commas allowed)."""
import argparse
import re

import numpy as np

from pipeline import open_build


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build")
    parser.add_argument("tokens")
    parser.add_argument("out")
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    tokens = [int(t) for t in re.findall(r"\d+", open(args.tokens).read())][:args.count]
    backend = open_build(args.build, prefill=False)
    rows = np.empty((len(tokens), backend.vocab_size), dtype=np.float32)
    for i, token in enumerate(tokens):
        backend.append(token)
        rows[i] = backend.logits.reshape(-1).float().numpy()
    backend.close()
    np.save(args.out, rows)
    print(f"wrote {rows.shape[0]} x {rows.shape[1]} logits to {args.out}")


if __name__ == "__main__":
    main()
