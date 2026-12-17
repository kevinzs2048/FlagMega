# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Board: speed at long contexts. For each prompt length, a fixed token sequence is prefilled from an empty context,
then --steps greedy tokens are decoded; prefill tok/s and the median decode ms/token after that prompt.

    python long_context.py BUILD [--lengths 4096,8192,16384] [--steps 64] [--out r.json]

The build needs a KV capacity above the longest length plus --steps (build.py --num-blocks 72: 18432 tokens)."""
import argparse
import json
import statistics
import time

from pipeline import open_build


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build")
    parser.add_argument("--lengths", default="4096,8192,16384")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--out")
    args = parser.parse_args()
    backend = open_build(args.build)
    results = {}
    for n in (int(x) for x in args.lengths.split(",")):
        if n + args.steps > backend.capacity:
            raise SystemExit(f"{n} + {args.steps} tokens exceed the build's capacity {backend.capacity}")
        tokens = [1000 + (i * 7919) % 20000 for i in range(n)]
        backend.reset()
        started = time.perf_counter()
        backend.prefill(tokens)
        token = backend.sample()
        prefill_s = time.perf_counter() - started
        times, generated = [], []
        for _ in range(args.steps):
            started = time.perf_counter()
            backend.append(token)
            token = backend.sample()
            times.append((time.perf_counter() - started) * 1e3)
            generated.append(token)
        results[n] = {"prefill_tok_s": round(n / prefill_s, 1), "decode_median_ms": round(statistics.median(times), 2),
                      "decode_tokens": generated}
        print(f"{n} tokens: prefill {n / prefill_s:.1f} tok/s, decode median {statistics.median(times):.2f} ms/token "
              f"({1e3 / statistics.median(times):.2f} tok/s)", flush=True)
    backend.close()
    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
