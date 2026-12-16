#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify exact greedy token-by-token parity for Plain, MTP, and DFlash2 on amd-gfx1151 INT4-gs32."""

from __future__ import annotations

import argparse
from pathlib import Path

from flagmega.runtime.amd_int4_gs32_engine import AmdInt4Gs32Engine


def _auto_draft(model_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = model_dir / rel
        if p.is_file():
            return p
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="INT4-gs32 ONNX model directory")
    parser.add_argument("--mtp-onnx", type=Path, help="Optional MTP ONNX path (auto-detected if omitted)")
    parser.add_argument("--dflash-onnx", type=Path, help="Optional DFlash2 ONNX path (auto-detected if omitted)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-seq", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    prompt = (
        "A ball is dropped from a height of 80 meters. Assuming g = 10 m/s^2 and "
        "ignoring air resistance, how long does it take to hit the ground?"
    )
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
    if not isinstance(ids, list):
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    prompt_ids = [int(x) for x in ids]
    stop_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()

    mtp_onnx = args.mtp_onnx or _auto_draft(
        args.model_dir, ("mtp/mtp_35b_v64k.onnx", "mtp_v64k/model.onnx", "mtp_v64k.onnx", "mtp/model.onnx")
    )
    dflash_onnx = args.dflash_onnx or _auto_draft(
        args.model_dir, ("dflash2/dflash2_35b_v64k.onnx", "dflash_v64k/model.onnx", "dflash_v64k.onnx", "dflash2/model.onnx")
    )

    engine = AmdInt4Gs32Engine(
        args.model_dir,
        mtp_onnx=mtp_onnx,
        dflash_onnx=dflash_onnx,
        max_seq=args.max_seq,
        device=args.device,
    )
    try:
        engine.warmup_graphs(max_k=7)
        plain = engine.generate(prompt_ids, max_new_tokens=args.max_new_tokens, stop_ids=stop_ids)
        ref_tokens = list(plain["tokens"])
        print(f"[Plain]   {len(ref_tokens)} tokens @ {plain['tok_s']:.2f} tok/s")

        if mtp_onnx is not None:
            mtp = engine.generate_mtp(
                prompt_ids, max_new_tokens=args.max_new_tokens, k=3, prob_thresh=0.6, kmin=1, stop_ids=stop_ids
            )
            assert list(mtp["tokens"]) == ref_tokens, "MTP output diverged from Plain baseline!"
            print(f"[MTP]     exact=True ({len(ref_tokens)}/{len(ref_tokens)}) @ {mtp['tok_s']:.2f} tok/s")

        if dflash_onnx is not None:
            dfl = engine.generate_dflash2(
                prompt_ids, max_new_tokens=args.max_new_tokens, k=7, prob_thresh=0.6, kmin=1, stop_ids=stop_ids
            )
            assert list(dfl["tokens"]) == ref_tokens, "DFlash2 output diverged from Plain baseline!"
            print(f"[DFlash2] exact=True ({len(ref_tokens)}/{len(ref_tokens)}) @ {dfl['tok_s']:.2f} tok/s")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
