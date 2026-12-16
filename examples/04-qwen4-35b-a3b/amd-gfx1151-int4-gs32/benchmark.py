#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark Qwen4-35B-A3B INT4-gs32 prefill, Plain, MTP, and DFlash2 decode on amd-gfx1151."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from flagmega.runtime.amd_int4_gs32_engine import AmdInt4Gs32Engine

DEFAULT_PROMPT = (
    "A ball is dropped from a height of 80 meters. Assuming g = 10 m/s^2 and "
    "ignoring air resistance, how long does it take to hit the ground and what "
    "is its final velocity? Show your steps clearly."
)


def _auto_draft(model_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = model_dir / rel
        if p.is_file():
            return p
    return None


def _encode_prompt(model_dir: Path, prompt: str, *, thinking: bool) -> tuple[list[int], set[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    messages = [{"role": "user", "content": prompt}]
    kwargs = {"tokenize": True, "add_generation_prompt": True}
    try:
        ids = tok.apply_chat_template(messages, enable_thinking=thinking, **kwargs)
    except TypeError:
        ids = tok.apply_chat_template(messages, **kwargs)
    if not isinstance(ids, list):
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    stop_ids = set()
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    return [int(x) for x in ids], stop_ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="INT4-gs32 ONNX model directory")
    parser.add_argument("--mtp-onnx", type=Path, help="Optional MTP ONNX path (auto-detected if omitted)")
    parser.add_argument("--dflash-onnx", type=Path, help="Optional DFlash2 ONNX path (auto-detected if omitted)")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["plain", "mtp", "dflash2"],
        choices=["prefill", "plain", "mtp", "dflash2"],
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--no-think", action="store_true", help="Disable thinking mode in chat template")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-seq", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--prefill-lens", type=int, nargs="+", default=[2048])
    parser.add_argument("--mtp-k", type=int, default=3)
    parser.add_argument("--mtp-prob-thresh", type=float, default=0.6)
    parser.add_argument("--mtp-kmin", type=int, default=1)
    parser.add_argument("--dflash-k", type=int, default=7)
    parser.add_argument("--dflash-prob-thresh", type=float, default=0.6)
    parser.add_argument("--dflash-kmin", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    mtp_onnx = args.mtp_onnx or (
        _auto_draft(args.model_dir, ("mtp/mtp_35b_v64k.onnx", "mtp_v64k/model.onnx", "mtp_v64k.onnx", "mtp/model.onnx"))
        if "mtp" in args.modes
        else None
    )
    dflash_onnx = args.dflash_onnx or (
        _auto_draft(args.model_dir, ("dflash2/dflash2_35b_v64k.onnx", "dflash_v64k/model.onnx", "dflash_v64k.onnx", "dflash2/model.onnx"))
        if "dflash2" in args.modes
        else None
    )

    need_max_seq = max(args.max_seq, (max(args.prefill_lens) + 64) if "prefill" in args.modes else 0)
    engine = AmdInt4Gs32Engine(
        args.model_dir,
        mtp_onnx=mtp_onnx,
        dflash_onnx=dflash_onnx,
        max_seq=need_max_seq,
        device=args.device,
    )
    try:
        if "prefill" in args.modes:
            for plen in args.prefill_lens:
                synth = [100 + (i * 131) % 30000 for i in range(plen)]
                # Warmup small chunk once
                engine.prefill(synth[: min(128, plen)], chunk_size=args.chunk_size)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                engine.prefill(synth, chunk_size=args.chunk_size)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                print(f"[Prefill pp{plen}] {dt:.3f}s ({plen / dt:.1f} tok/s)")

        if any(m in args.modes for m in ("plain", "mtp", "dflash2")):
            prompt_ids, stop_ids = _encode_prompt(args.model_dir, args.prompt, thinking=not args.no_think)
            engine.warmup_graphs(max_k=max(args.mtp_k, args.dflash_k), long_ctx=(need_max_seq > 4096))

            if "plain" in args.modes:
                res = engine.generate(
                    prompt_ids, max_new_tokens=args.max_new_tokens, stop_ids=stop_ids, chunk_size=args.chunk_size
                )
                print(
                    f"[Plain] tokens={res['new_tokens']} prefill={res['prefill_s']:.3f}s "
                    f"decode={res['decode_s']:.3f}s ({res['tok_s']:.2f} tok/s, {res['ms_per_tok']:.2f} ms/tok)"
                )

            if "mtp" in args.modes:
                if mtp_onnx is None:
                    raise SystemExit("MTP requested but no MTP ONNX checkpoint was found; pass --mtp-onnx.")
                res = engine.generate_mtp(
                    prompt_ids,
                    max_new_tokens=args.max_new_tokens,
                    k=args.mtp_k,
                    prob_thresh=args.mtp_prob_thresh,
                    kmin=args.mtp_kmin,
                    stop_ids=stop_ids,
                    chunk_size=args.chunk_size,
                )
                print(
                    f"[MTP k={args.mtp_k}] tokens={res['new_tokens']} decode={res['decode_s']:.3f}s "
                    f"({res['tok_s']:.2f} tok/s, accept={res.get('accept_rate', 0.0) * 100:.1f}%)"
                )

            if "dflash2" in args.modes:
                if dflash_onnx is None:
                    raise SystemExit("DFlash2 requested but no DFlash2 ONNX checkpoint was found; pass --dflash-onnx.")
                res = engine.generate_dflash2(
                    prompt_ids,
                    max_new_tokens=args.max_new_tokens,
                    k=args.dflash_k,
                    prob_thresh=args.dflash_prob_thresh,
                    kmin=args.dflash_kmin,
                    stop_ids=stop_ids,
                    chunk_size=args.chunk_size,
                )
                print(
                    f"[DFlash2 k={args.dflash_k}] tokens={res['new_tokens']} decode={res['decode_s']:.3f}s "
                    f"({res['tok_s']:.2f} tok/s, accept={res.get('accept_rate', 0.0) * 100:.1f}%)"
                )
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
