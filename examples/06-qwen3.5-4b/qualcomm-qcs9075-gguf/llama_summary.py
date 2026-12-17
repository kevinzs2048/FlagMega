# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Summary of a llama_performance run (the JSON it prints): median and mean ms per decode step."""
import json
import statistics
import sys

run = json.load(open(sys.argv[1]))
latency = run["latency_ms"]
print(f"llama.cpp {sys.argv[1]}: median {statistics.median(latency):.2f} ms/token "
      f"({1e3 / statistics.median(latency):.2f} tok/s), mean {statistics.mean(latency):.2f}, {len(latency)} steps, "
      f"prompt {run['prompt_token_count']} tokens")
