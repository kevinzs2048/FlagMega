#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark Qwen4-35B-A3B Q4_K_M prefill, HIP-Graph decode, and optional MTP on amd-gfx1151."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from flagmega.runtime.loader import load_runtime


def _build_prompt_ids(prompt_len: int, tokenizer_dir: Path | None, prompt: str | None) -> list[int]:
    if tokenizer_dir is not None and prompt is not None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
        return list(tok.encode(prompt))
    # Deterministic synthetic token sequence in valid vocabulary range.
    return [100 + (i * 131) % 30000 for i in range(prompt_len)]


def _run_plain(runtime, prompt_ids: list[int], gen_tokens: int, chunk_size: int, device: str) -> tuple[list[int], float, float]:
    state = runtime.create_state(max_sequence_length=len(prompt_ids) + gen_tokens + 64)
    logits, next_tok = runtime.create_outputs()
    inp = torch.empty((1,), dtype=torch.int32, device=device)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first_logits, first_tok = runtime.prefill(prompt_ids, state, chunk_size=chunk_size)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    del first_logits

    tokens = [int(first_tok)]
    if gen_tokens <= 1:
        return tokens, prefill_s, 0.0

    inp[0] = tokens[0]
    runtime.prepare(inp, state, logits=logits, next_token=next_tok)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        runtime.run_into(logits, next_tok, inp, state)
        tok = int(next_tok.item())
        tokens.append(tok)
        inp[0] = tok
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    return tokens, prefill_s, decode_s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Compiled amd-gfx1151 Q4_K_M artifact directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompt-len", type=int, default=2048, help="Synthetic prompt length (ignored if --tokenizer + --prompt set)")
    parser.add_argument("--tokenizer", type=Path, help="Optional tokenizer directory")
    parser.add_argument("--prompt", type=str, help="Optional text prompt (requires --tokenizer)")
    parser.add_argument("--chunk-size", type=int, default=2048, help="Chunked WMMA prefill chunk size")
    parser.add_argument("--gen-tokens", type=int, default=128, help="Tokens to generate")
    parser.add_argument("--mtp-gguf", type=Path, help="Optional MTP draft GGUF path")
    parser.add_argument("--num-drafts", type=int, default=2, help="Number of MTP draft tokens per step")
    parser.add_argument("--verify", action="store_true", help="Verify greedy exact token match between plain and MTP")
    args = parser.parse_args()

    prompt_ids = _build_prompt_ids(args.prompt_len, args.tokenizer, args.prompt)
    runtime = load_runtime(args.artifact, device=args.device)
    try:
        # Warmup compile/graph capture on a short run.
        _run_plain(runtime, prompt_ids[: min(16, len(prompt_ids))], 4, args.chunk_size, args.device)

        plain_tokens, prefill_s, decode_s = _run_plain(
            runtime, prompt_ids, args.gen_tokens, args.chunk_size, args.device
        )
        n_dec = max(len(plain_tokens) - 1, 0)
        prefill_tps = len(prompt_ids) / prefill_s if prefill_s > 0 else 0.0
        decode_tps = n_dec / decode_s if decode_s > 0 else 0.0
        print(
            f"[Plain] prompt={len(prompt_ids)} prefill={prefill_s:.3f}s ({prefill_tps:.1f} tok/s) "
            f"decode={decode_s:.3f}s ({decode_tps:.2f} tok/s, {1000.0 / decode_tps if decode_tps else 0.0:.2f} ms/tok)"
        )

        if args.mtp_gguf is not None:
            from flagmega.runtime.amd_mtp_engine import AmdMtpEngine

            max_seq = len(prompt_ids) + args.gen_tokens + 64
            mtp = AmdMtpEngine(runtime, args.mtp_gguf, max_seq=max_seq)
            state = runtime.create_state(max_sequence_length=max_seq)
            mtp_state = mtp.create_mtp_state()
            mtp.warmup_graphs(state, mtp_state, num_drafts=args.num_drafts)
            state = runtime.create_state(max_sequence_length=max_seq)
            res = mtp.generate_mtp(
                prompt_ids,
                state,
                max_new_tokens=args.gen_tokens,
                num_drafts=args.num_drafts,
                eos_token_id=None,
                use_graph=True,
            )
            print(
                f"[MTP k={args.num_drafts}] decode={res['decode_s']:.3f}s "
                f"({res['decode_tok_s']:.2f} tok/s, accept={res['accept_rate'] * 100:.1f}%)"
            )
            if args.verify:
                mtp_tokens = list(res["tokens"])
                assert mtp_tokens == plain_tokens, (
                    f"MTP/Plain greedy mismatch: plain[:16]={plain_tokens[:16]} vs mtp[:16]={mtp_tokens[:16]}"
                )
                print(f"[Verify] Exact greedy token match: {len(plain_tokens)}/{len(plain_tokens)} tokens identical.")
    finally:
        if hasattr(runtime, "close"):
            runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
