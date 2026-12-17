# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Board: decode and prefill speed of a build.

    python benchmark.py BUILD [--steps 64] [--repeats 3] [--prefill 288,960,2304] [--llama-json lp.json] [--out r.json]

Decode is timed like llama_performance.cpp: one step = append(token) + the greedy token back on the host. The first
--steps inputs are the prompt tokens of --llama-json (a llama_performance run) when given, else token 1 followed by
the model's own greedy tokens. One warmup step, one untimed trajectory run, then --repeats + 1 timed runs from an
empty context (the first discarded); every run must produce the same tokens. Reported: the median and mean ms
of all timed steps (llama_performance.cpp's statistic).
Prefill: a fixed token sequence of each length from an empty context, median of 3 runs, in tokens per second."""
import argparse
import json
import statistics
import time

from pipeline import open_build


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefill", default="288,960,2304", help="prompt lengths; empty to skip")
    parser.add_argument("--llama-json", help="llama_performance output: decode the same input tokens")
    parser.add_argument("--out", help="write the results as JSON")
    args = parser.parse_args()

    lengths = [int(n) for n in args.prefill.split(",") if n]
    backend = open_build(args.build, prefill=bool(lengths))
    result = {"build": args.build, "load_ms": round(backend.load_ms), "prefill_chunks": list(backend.prefill_sets)}

    forced = []
    if args.llama_json:
        run = json.load(open(args.llama_json))
        forced = run["input_tokens"][:run["prompt_token_count"]]

    def step(token):
        started = time.perf_counter()
        backend.append(token)
        sampled = backend.sample()
        return sampled, (time.perf_counter() - started) * 1e3

    step(1)  # warmup
    backend.reset()
    inputs, outputs, token = [], [], 1
    for i in range(args.steps):
        token = forced[i] if i < len(forced) else token
        inputs.append(token)
        token, _ = step(token)
        outputs.append(token)
    latencies = []
    for repeat in range(args.repeats + 1):
        backend.reset()
        for i, token in enumerate(inputs):
            sampled, ms = step(token)
            if sampled != outputs[i]:
                raise SystemExit(f"decode run {repeat} changed its tokens")
            if repeat:
                latencies.append(ms)
    result["decode_median_ms"] = round(statistics.median(latencies), 2)
    result["decode_mean_ms"] = round(statistics.mean(latencies), 2)
    result["decode_input_tokens"], result["decode_tokens"] = inputs, outputs
    line = (f"decode: median {result['decode_median_ms']} ms/token ({1e3 / result['decode_median_ms']:.2f} tok/s), "
            f"mean {result['decode_mean_ms']}, {len(latencies)} steps")
    if args.llama_json:
        theirs = json.load(open(args.llama_json))["tokens"]
        diff = [i for i in range(max(0, len(forced) - 1), args.steps) if outputs[i] != theirs[i]]
        result["first_diff_vs_llama"] = diff[0] if diff else None
        line += f", first token differing from llama.cpp: {result['first_diff_vs_llama']}"
    print(line, flush=True)

    result["prefill_tok_s"] = {}
    for n in lengths:
        tokens = [1000 + (i * 7919) % 20000 for i in range(n)]
        times = []
        for _ in range(3):
            backend.reset()
            started = time.perf_counter()
            backend.prefill(tokens)
            backend.sample()
            times.append(time.perf_counter() - started)
        result["prefill_tok_s"][n] = round(n / statistics.median(times), 1)
        print(f"prefill {n}: {result['prefill_tok_s'][n]} tok/s", flush=True)
    backend.close()
    if args.out:
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
