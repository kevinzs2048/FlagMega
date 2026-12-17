# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare next-token logits of the same token sequence: perplexity of each set, and KL / top-1 agreement against
the first set (the reference, e.g. llama.cpp Hexagon).

    python compare_logits.py TOKENS.txt REFERENCE OTHER [...]

A set is a .npy (dump_logits.py) or raw FP32 rows (llama.cpp dumplogits, --vocab columns)."""
import argparse
import re

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tokens")
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--vocab", type=int, default=248320)
    args = parser.parse_args()
    tokens = np.array([int(t) for t in re.findall(r"\d+", open(args.tokens).read())])
    load = lambda p: (np.load(p, mmap_mode="r") if p.endswith(".npy")
                      else np.memmap(p, dtype=np.float32, mode="r").reshape(-1, args.vocab))
    sets = [(p, load(p)) for p in args.sets]
    n = min(min(len(a) for _, a in sets), len(tokens)) - 1

    def log_softmax(rows):
        rows = rows.astype(np.float64)
        rows = rows - rows.max(-1, keepdims=True)
        return rows - np.log(np.exp(rows).sum(-1, keepdims=True))

    reference = None
    for name, rows in sets:
        nll, kl, agree = 0.0, [], 0
        for start in range(0, n, 64):
            end = min(n, start + 64)
            x = log_softmax(np.asarray(rows[start:end]))
            nll -= x[np.arange(end - start), tokens[start + 1:end + 1]].sum()
            if reference is not None:
                y = log_softmax(np.asarray(reference[start:end]))
                kl += (np.exp(y) * (y - x)).sum(-1).tolist()
                agree += int((x.argmax(-1) == y.argmax(-1)).sum())
        line = f"{name}: PPL {np.exp(nll / n):.4f}"
        if reference is not None:
            line += (f"; vs reference: KL mean {np.mean(kl):.3e} p99 {np.percentile(kl, 99):.3e} "
                     f"max {max(kl):.3e}; top-1 agree {agree}/{n}")
        print(line, flush=True)
        if reference is None:
            reference = rows


if __name__ == "__main__":
    main()
