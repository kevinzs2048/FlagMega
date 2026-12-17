# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native AMD RDNA3.5 INT4-gs32 runtime engine (Chunked WMMA Prefill + HIP-Graph Plain & MTP Decode).

Loads symmetric INT4-gs32 ONNX external-data checkpoints directly into GPU memory
and executes:
  1. Chunked FP16 WMMA Prefill (dense INT4-gs32 WMMA + MoE INT4-gs32 WMMA +
     Triton GDN WY C=32 + dense causal FlashAttention + batched MTP KV prefill).
  2. HIP-Graph Plain Decode (T=1 DP4A INT4-gs32 kernels + overlapped mmap Engram).
  3. HIP-Graph MTP Speculative Decode (1-layer draft with v64k head + confidence
     gating + zero-copy deferred-commit multi-token target verification T=2..4).
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flagmega.runtime.amd_chunked_prefill import (
    _gdn_beta_g_kernel,
    _gdn_wy_recurrence_c32_kernel,
    _moe_gather_sum8_shared_kernel,
    _ple_conv_add_kernel,
)
from flagmega.runtime.host_staging import ngram_rows

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_LIBC: ctypes.CDLL | None = None
_MADV_WILLNEED = 3

_ONNX_DTYPE_MAP: dict[int, tuple[np.dtype, torch.dtype]] = {
    1: (np.dtype(np.float32), torch.float32),
    2: (np.dtype(np.uint8), torch.uint8),
    3: (np.dtype(np.int8), torch.int8),
    6: (np.dtype(np.int32), torch.int32),
    7: (np.dtype(np.int64), torch.int64),
    10: (np.dtype(np.float16), torch.float16),
    17: (np.dtype(np.uint8), torch.uint8),  # FLOAT8E4M3FN stored as raw uint8
}


def _get_libc() -> ctypes.CDLL | None:
    global _LIBC
    if _LIBC is None and sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            libc.madvise.restype = ctypes.c_int
            _LIBC = libc
        except OSError:
            return None
    return _LIBC


def _find_hipcc() -> tuple[str, str | None]:
    """Locate a portable hipcc executable and optional ROCM_PATH root."""
    for env_key in ("FLAGMEGA_HIPCC", "HIPCC"):
        cand = os.environ.get(env_key)
        if cand and Path(cand).exists():
            p = Path(cand).resolve()
            rocm = str(p.parent.parent) if p.parent.name == "bin" else os.environ.get("ROCM_PATH")
            return str(p), rocm
    rocm = os.environ.get("ROCM_PATH")
    if rocm and Path(rocm, "bin", "hipcc").exists():
        return str(Path(rocm, "bin", "hipcc")), rocm
    which = shutil.which("hipcc")
    if which and Path(which).exists():
        p = Path(which).resolve()
        return str(p), (str(p.parent.parent) if p.parent.name == "bin" else None)
    spec = importlib.util.find_spec("_rocm_sdk_devel")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            cand = Path(loc, "bin", "hipcc")
            if cand.exists():
                return str(cand), str(loc)
    if Path("/opt/rocm/bin/hipcc").exists():
        return "/opt/rocm/bin/hipcc", "/opt/rocm"
    raise RuntimeError(
        "Could not find hipcc to build amd_int4_gs32_hip.cpp. "
        "Set FLAGMEGA_HIPCC, HIPCC, or ROCM_PATH, or install ROCm."
    )


def _load_int4_gs32_hip_lib() -> ctypes.CDLL:
    src = Path(__file__).with_name("amd_int4_gs32_hip.cpp")
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache_dir = Path(os.environ.get("FLAGMEGA_CACHE_DIR", Path.home() / ".cache" / "flagmega"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libflagmega_amd_int4_gs32_{src_hash}.so"
    key = str(so_path)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    if not so_path.exists():
        hipcc, rocm = _find_hipcc()
        env = dict(os.environ)
        if rocm:
            env["ROCM_PATH"] = rocm
        tmp_so = so_path.with_suffix(".so.tmp")
        subprocess.run(
            [hipcc, "-shared", "-fPIC", "-O3", "--offload-arch=gfx1151", str(src), "-o", str(tmp_so)],
            check=True,
            env=env,
        )
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    vp, ci = ctypes.c_void_p, ctypes.c_int
    sigs = {
        "launch_i4_quant_q8_1": [vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_gemv": [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp],
        "launch_i4_router_gemv": [vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_hc_inject_norm_q8": [vp, vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_hc_down_gate": [vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_hc_up_collapse_q8": [vp, vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_moe_route_dedup": [vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_moe_gate_up_silu_with_shared": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_moe_down_with_shared": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_moe_sum8_shared": [vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_fp16_embed": [vp, vp, vp, ci, ci, vp],
        "launch_i4_fp8_engram_dequant": [vp, vp, vp, ci, vp],
        "launch_i4_engram_gate_norm": [vp, vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_ple_conv_commit_verify": [vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_gdn_conv_qk": [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_gdn_ab_beta_g": [vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_gdn_commit_verify": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_gdn_save_prev": [vp, vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_gdn_out_norm_gate_q8": [vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_qsa_norm_rope_write_kv": [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_qsa_attn_gate_q8": [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp],
        "launch_i4_streams_mean4_tap": [vp, vp, ci, ci, ci, vp],
        "launch_i4_dfl_build_block_embed": [vp, vp, vp, ci, vp],
        "launch_i4_quant_f16_q8_1": [vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_dfl_rmsnorm_q8": [vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_dfl_ctx_kv_norm_rope": [vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_dfl_dyn_conv": [vp, vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_dfl_blk_qkv_norm_rope": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp],
        "launch_i4_dfl_attn_q8": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp],
        "launch_i4_dfl_silu_mul_q8": [vp, vp, vp, vp, vp],
        "launch_i4_dfl_topk16": [vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_dfl_selector_walk": [vp, vp, vp, vp, vp, vp, vp, vp, vp],
        "launch_i4_hyper_inject_only": [vp, vp, vp, ci, vp],
        "launch_i4_mtp_pre_fc_norm": [vp, vp, vp, vp, vp, vp],
        "launch_i4_mtp_add_eh": [vp, vp, vp],
        "launch_i4_argmax": [vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_top1_prob": [vp, vp, vp, vp, ci, vp],
        "launch_i4_wmma_dense_gemm": [vp, vp, vp, vp, ci, ci, ci, vp],
        "launch_i4_wmma_dense_gemm_f16": [vp, vp, vp, vp, ci, ci, ci, vp],
        "launch_i4_wmma_hc_down_gate_f16": [vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_wmma_hc_up_collapse": [vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_prefill_hc_inject_norm_f16": [vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_gdn_wy_prep_c32": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp],
        "i4_gather_engram_host_c": [vp, vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, vp, vp, vp, vp, ci],
        "launch_i4_gpu_engram_gather_dequant": [vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_wmma_moe_gate_up_silu": [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_wmma_moe_down": [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_wmma_moe_down_atomic": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_build_moe_tiles": [vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_prefill_gdn_conv_tiled": [vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_prefill_qsa_idx_norm_rope_pool": [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp],
        "launch_i4_prefill_moe_route_sort": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp],
        "launch_i4_prefill_shared_down_gated": [vp, vp, vp, vp, vp, vp, vp, ci, vp],
        "launch_i4_qsa_attn_gate_q8_splitkv": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp],
        "launch_i4_dfl_attn_q8_splitkv": [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp],
        "launch_i4_prefill_gdn_ab_beta_g": [vp, vp, vp, vp, vp, vp, ci, vp],
    }
    for fn, args in sigs.items():
        f = getattr(lib, fn)
        f.argtypes = args
        f.restype = None
    _LIB_CACHE[key] = lib
    return lib


# ---------------------------------------------------------------------------
# Minimal zero-dependency ONNX initializer parser
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _iter_proto_fields(buf: bytes, start: int = 0, end: int | None = None):
    pos = start
    end = len(buf) if end is None else end
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            val, pos = _read_varint(buf, pos)
        elif wt == 1:
            val = buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            val = (pos, pos + ln)
            pos += ln
        elif wt == 5:
            val = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wt}")
        yield fn, wt, val


def _parse_onnx_initializers(onnx_path: str | Path) -> dict[str, tuple[int, tuple[int, ...], bytes | None, dict[str, str]]]:
    buf = Path(onnx_path).read_bytes()
    inits: dict[str, tuple[int, tuple[int, ...], bytes | None, dict[str, str]]] = {}
    for fn, wt, val in _iter_proto_fields(buf):
        if fn != 7:
            continue
        for gfn, _, gval in _iter_proto_fields(buf, val[0], val[1]):
            if gfn != 5:
                continue
            dims: list[int] = []
            dt = 0
            name = ""
            raw: bytes | None = None
            ext: dict[str, str] = {}
            for tfn, twt, tval in _iter_proto_fields(buf, gval[0], gval[1]):
                if tfn == 1 and twt == 0:
                    dims.append(int(tval))
                elif tfn == 1 and twt == 2:
                    p, pe = tval
                    while p < pe:
                        v, p = _read_varint(buf, p)
                        dims.append(int(v))
                elif tfn == 2:
                    dt = int(tval)
                elif tfn == 8:
                    name = buf[tval[0] : tval[1]].decode()
                elif tfn == 9:
                    raw = buf[tval[0] : tval[1]]
                elif tfn == 13:
                    k = v = ""
                    for kfn, _, kval in _iter_proto_fields(buf, tval[0], tval[1]):
                        if kfn == 1:
                            k = buf[kval[0] : kval[1]].decode()
                        elif kfn == 2:
                            v = buf[kval[0] : kval[1]].decode()
                    ext[k] = v
            inits[name] = (dt, tuple(dims), raw, ext)
    return inits


class _ExternalMmapReader:
    """Memory-mapped reader for ONNX external data files."""

    def __init__(self, base_dir: Path):
        self._base = base_dir
        self._files: dict[str, tuple[Any, mmap.mmap]] = {}

    def get_mmap(self, location: str) -> mmap.mmap:
        if location not in self._files:
            path = self._base / location
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._files[location] = (f, mm)
        return self._files[location][1]

    def load_numpy(self, meta: tuple[int, tuple[int, ...], bytes | None, dict[str, str]]) -> np.ndarray:
        dt, dims, raw, ext = meta
        np_dt, _ = _ONNX_DTYPE_MAP[dt]
        if raw is not None:
            arr = np.frombuffer(raw, dtype=np_dt)
        else:
            mm = self.get_mmap(ext["location"])
            off = int(ext.get("offset", 0))
            ln = int(ext["length"])
            arr = np.frombuffer(mm, dtype=np_dt, count=ln // np_dt.itemsize, offset=off)
        return arr.reshape(dims) if dims else arr.reshape(())

    def load_gpu(
        self,
        meta: tuple[int, tuple[int, ...], bytes | None, dict[str, str]],
        device: torch.device,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        arr = self.load_numpy(meta)
        t = torch.from_numpy(np.array(arr, copy=True)).to(device=device, non_blocking=False)
        del arr
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        return t.contiguous()

    def close(self) -> None:
        import gc
        gc.collect()
        for f, mm in self._files.values():
            try:
                mm.close()
            except BufferError:
                pass
            f.close()
        self._files.clear()


def _build_fp8_e4m3fn_lut(scale: float, device: torch.device) -> torch.Tensor:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 7:
            val = 0.0
        elif exp == 0:
            val = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            val = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = val * scale
    return torch.from_numpy(lut).to(device=device)


def _dequant_i4_row_fp32(q4: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize a single INT4-gs32 row [1, K/32, 16] -> [K] FP32."""
    u = q4.reshape(-1, 16)
    lo = (u & 0xF).astype(np.int32) - 8
    hi = ((u >> 4) & 0xF).astype(np.int32) - 8
    vals = np.empty((u.shape[0], 32), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    sc = scales.reshape(-1, 1).astype(np.float32)
    return (vals * sc).reshape(-1)


# ---------------------------------------------------------------------------
# Triton Prefill Kernels (dense FP16 KV FlashAttention + HC + PLE + QSA)
# ---------------------------------------------------------------------------
@triton.jit
def _i4_hc_down_gate_f16_kernel(down_all_ptr, down_act_f16_ptr, inj_out_ptr, T, HAS_INJ: tl.constexpr):
    t = tl.program_id(0)
    stride = 260 if HAS_INJ else 256
    d = tl.arange(0, 256)
    x = tl.load(down_all_ptr + t.to(tl.int64) * stride + d) * 0.25
    y = x * tl.sigmoid(x)
    tl.store(down_act_f16_ptr + t.to(tl.int64) * 256 + d, y.to(tl.float16))
    if HAS_INJ:
        s = tl.arange(0, 4)
        g = tl.load(down_all_ptr + t.to(tl.int64) * stride + 256 + s) * 0.25
        tl.store(inj_out_ptr + t.to(tl.int64) * 4 + s, tl.sigmoid(g) * 2.0)


@triton.jit
def _i4_gdn_out_norm_gate_f16_kernel(core_ptr, qkvz_ptr, norm_w_ptr, out_f16_ptr, T):
    h = tl.program_id(0)
    t = tl.program_id(1)
    d = tl.arange(0, 128)
    off = (t.to(tl.int64) * 32 + h) * 128 + d
    x = tl.load(core_ptr + off)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 128.0) + 1e-6)
    w = tl.load(norm_w_ptr + d).to(tl.float32)
    z = tl.load(qkvz_ptr + t.to(tl.int64) * 12288 + 8192 + h * 128 + d).to(tl.float32)
    tl.store(out_f16_ptr + off, (x * inv * w * tl.sigmoid(z)).to(tl.float16))


@triton.jit
def _i4_qsa_norm_rope_dense_kv_kernel(
    qkv_ptr, qw_ptr, kw_ptr, cos_ptr, sin_ptr, q_f16_ptr, kc_ptr, vc_ptr,
    T, pos0, qkv_stride: tl.constexpr,
):
    hb = tl.program_id(0)  # 0..15=Q, 16..17=K(+V)
    t = tl.program_id(1)
    d = tl.arange(0, 256)
    pos = pos0 + t
    is_k = hb >= 16
    h = hb - 16 if is_k else hb
    row_base = t.to(tl.int64) * qkv_stride
    src_off = row_base + ((4096 + h * 256) if is_k else (h * 256)) + d
    x = tl.load(qkv_ptr + src_off).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 256.0) + 1e-6)
    w = tl.load((kw_ptr if is_k else qw_ptr) + d).to(tl.float32)
    y = x * inv * w

    # Partial RoPE on first 64 dims: (y[0:32], y[32:64])
    d32 = tl.arange(0, 32)
    x0 = tl.load(qkv_ptr + row_base + ((4096 + h * 256) if is_k else (h * 256)) + d32).to(tl.float32)
    x1 = tl.load(qkv_ptr + row_base + ((4096 + h * 256) if is_k else (h * 256)) + 32 + d32).to(tl.float32)
    w0 = tl.load((kw_ptr if is_k else qw_ptr) + d32).to(tl.float32)
    w1 = tl.load((kw_ptr if is_k else qw_ptr) + 32 + d32).to(tl.float32)
    y0 = x0 * inv * w0
    y1 = x1 * inv * w1
    cs = tl.load(cos_ptr + pos.to(tl.int64) * 32 + d32).to(tl.float32)
    sn = tl.load(sin_ptr + pos.to(tl.int64) * 32 + d32).to(tl.float32)
    r0 = (y0 * cs - y1 * sn).to(tl.float16)
    r1 = (y1 * cs + y0 * sn).to(tl.float16)

    if is_k:
        kv_base = (pos.to(tl.int64) * 2 + h) * 256
        tl.store(kc_ptr + kv_base + d, y.to(tl.float16))
        tl.store(kc_ptr + kv_base + d32, r0)
        tl.store(kc_ptr + kv_base + 32 + d32, r1)
        vv = tl.load(qkv_ptr + row_base + 4608 + h * 256 + d)
        tl.store(vc_ptr + kv_base + d, vv.to(tl.float16))
    else:
        q_base = (t.to(tl.int64) * 16 + h) * 256
        tl.store(q_f16_ptr + q_base + d, y.to(tl.float16))
        tl.store(q_f16_ptr + q_base + d32, r0)
        tl.store(q_f16_ptr + q_base + 32 + d32, r1)


@triton.jit
def _i4_qsa_flash_attn_dense_causal_kernel(
    q_ptr, kc_ptr, vc_ptr, gate_ptr, out_f16_ptr,
    T, pos0, KV_LEN,
    scale: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    gate_stride: tl.constexpr, gate_off: tl.constexpr,
):
    """Causal WMMA FlashAttention + fused separate sigmoid gate on dense FP16 KV."""
    hq = tl.program_id(0)
    pid_m = tl.program_id(1)
    hkv = hq // 8
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < T
    q_pos = pos0 + rm
    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    q_base = rm[:, None].to(tl.int64) * 4096 + hq * 256
    q0 = tl.load(q_ptr + q_base + d0[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_ptr + q_base + d1[None, :], mask=m_mask[:, None], other=0.0)
    m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc0 = tl.zeros((BM, 128), dtype=tl.float32)
    acc1 = tl.zeros((BM, 128), dtype=tl.float32)
    max_kv = tl.minimum(pos0 + (pid_m + 1) * BM, KV_LEN)
    rn0 = tl.arange(0, BN)
    for k_start in tl.range(0, max_kv, BN):
        rn = k_start + rn0
        k_mask = rn < KV_LEN
        kv_base = rn[:, None].to(tl.int64) * 512 + hkv * 256
        k0 = tl.load(kc_ptr + kv_base + d0[None, :], mask=k_mask[:, None], other=0.0)
        k1 = tl.load(kc_ptr + kv_base + d1[None, :], mask=k_mask[:, None], other=0.0)
        sc = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * scale
        causal = (rn[None, :] <= q_pos[:, None]) & k_mask[None, :]
        sc = tl.where(causal, sc, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(sc, axis=1))
        o_m = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.where(l_i > 0.0, tl.exp2((m_i - o_m) * 1.4426950408889634), 0.0)
        p = tl.where(causal, tl.exp2((sc - o_m[:, None]) * 1.4426950408889634), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij
        p_f16 = p.to(tl.float16)
        v0 = tl.load(vc_ptr + kv_base + d0[None, :], mask=k_mask[:, None], other=0.0)
        v1 = tl.load(vc_ptr + kv_base + d1[None, :], mask=k_mask[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_f16, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_f16, v1)
    inv_l = 1.0 / tl.maximum(l_i, 1e-20)
    g_base = rm[:, None].to(tl.int64) * gate_stride + gate_off + hq * 256
    g0 = tl.load(gate_ptr + g_base + d0[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    g1 = tl.load(gate_ptr + g_base + d1[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    tl.store(out_f16_ptr + q_base + d0[None, :], (acc0 * inv_l[:, None] * tl.sigmoid(g0)).to(tl.float16), mask=m_mask[:, None])
    tl.store(out_f16_ptr + q_base + d1[None, :], (acc1 * inv_l[:, None] * tl.sigmoid(g1)).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _i4_qsa_flash_attn_gqa_causal_kernel(
    q_ptr, kc_ptr, vc_ptr, gate_ptr, out_f16_ptr,
    T, pos0, KV_LEN,
    scale: tl.constexpr, BM_TOK: tl.constexpr, GQA_BLK: tl.constexpr, BN: tl.constexpr,
    gate_stride: tl.constexpr, gate_off: tl.constexpr,
):
    """GQA-8 packed causal FlashAttention + fused sigmoid gate (30.2 ms vs 44.5 ms PyTorch SDPA @ pp2048!)."""
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    h_start = pid_h * GQA_BLK
    hkv = h_start // 8
    BM_M: tl.constexpr = BM_TOK * GQA_BLK
    rm_flat = tl.arange(0, BM_M)
    rt = pid_m * BM_TOK + (rm_flat // GQA_BLK)
    rh = h_start + (rm_flat % GQA_BLK)
    m_mask = rt < T
    q_pos = pos0 + rt
    max_pos = tl.minimum(pos0 + (pid_m + 1) * BM_TOK, KV_LEN)
    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    q_base = rt[:, None].to(tl.int64) * 4096 + rh[:, None].to(tl.int64) * 256
    q0 = tl.load(q_ptr + q_base + d0[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_ptr + q_base + d1[None, :], mask=m_mask[:, None], other=0.0)
    m_i = tl.full((BM_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM_M,), dtype=tl.float32)
    acc0 = tl.zeros((BM_M, 128), dtype=tl.float32)
    acc1 = tl.zeros((BM_M, 128), dtype=tl.float32)
    rn0 = tl.arange(0, BN)
    s_log2: tl.constexpr = scale * 1.4426950408889634
    for n_start in tl.range(0, max_pos, BN):
        rn = n_start + rn0
        n_mask = rn < KV_LEN
        kv_base = rn[:, None].to(tl.int64) * 512 + hkv * 256
        k0 = tl.load(kc_ptr + kv_base + d0[None, :], mask=n_mask[:, None], other=0.0)
        k1 = tl.load(kc_ptr + kv_base + d1[None, :], mask=n_mask[:, None], other=0.0)
        sc = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * s_log2
        causal = n_mask[None, :] & (rn[None, :] <= q_pos[:, None])
        sc = tl.where(causal, sc, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(sc, axis=1))
        o_m = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.where(l_i > 0.0, tl.exp2(m_i - o_m), 0.0)
        p = tl.where(causal, tl.exp2(sc - o_m[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij
        p_f16 = p.to(tl.float16)
        v0 = tl.load(vc_ptr + kv_base + d0[None, :], mask=n_mask[:, None], other=0.0)
        v1 = tl.load(vc_ptr + kv_base + d1[None, :], mask=n_mask[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_f16, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_f16, v1)
    inv_l = 1.0 / tl.maximum(l_i, 1e-20)
    g_base = rt[:, None].to(tl.int64) * gate_stride + gate_off + rh[:, None].to(tl.int64) * 256
    g0 = tl.load(gate_ptr + g_base + d0[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    g1 = tl.load(gate_ptr + g_base + d1[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    tl.store(out_f16_ptr + q_base + d0[None, :], (acc0 * inv_l[:, None] * tl.sigmoid(g0)).to(tl.float16), mask=m_mask[:, None])
    tl.store(out_f16_ptr + q_base + d1[None, :], (acc1 * inv_l[:, None] * tl.sigmoid(g1)).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _i4_qsa_flash_attn_dense_sparse_kernel(
    q_ptr, kc_ptr, vc_ptr, gate_ptr, idx_ptr, out_f16_ptr,
    T, pos0, KV_LEN, n_groups_sel,
    scale: tl.constexpr, BM_TOK: tl.constexpr, GQA_BLK: tl.constexpr, BN: tl.constexpr,
    IDX_SHIFT: tl.constexpr, gate_stride: tl.constexpr, gate_off: tl.constexpr,
):
    """GQA-8 packed causal sparse QSA WMMA FlashAttention (token_budget=2048, compress_ratio=4)."""
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    h_start = pid_h * GQA_BLK
    hkv = h_start // 8
    BM_M: tl.constexpr = BM_TOK * GQA_BLK
    rm_flat = tl.arange(0, BM_M)
    rt = pid_m * BM_TOK + (rm_flat // GQA_BLK)
    rh = h_start + (rm_flat % GQA_BLK)
    m_mask = rt < T
    q_pos = pos0 + rt
    d0 = tl.arange(0, 128)
    d1 = 128 + d0
    q_base = rt[:, None].to(tl.int64) * 4096 + rh[:, None].to(tl.int64) * 256
    q0 = tl.load(q_ptr + q_base + d0[None, :], mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_ptr + q_base + d1[None, :], mask=m_mask[:, None], other=0.0)
    m_i = tl.full((BM_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BM_M,), dtype=tl.float32)
    acc0 = tl.zeros((BM_M, 128), dtype=tl.float32)
    acc1 = tl.zeros((BM_M, 128), dtype=tl.float32)
    n_toks = n_groups_sel * 4
    rn0 = tl.arange(0, BN)
    idx_row = pid_m >> IDX_SHIFT
    s_log2: tl.constexpr = scale * 1.4426950408889634
    for t_start in tl.range(0, n_toks, BN):
        slot = t_start + rn0
        s_mask = slot < n_toks
        grp = tl.load(idx_ptr + idx_row * n_groups_sel + (slot >> 2), mask=s_mask, other=-1)
        tok = (grp << 2) + (slot & 3)
        valid_tok = s_mask & (grp >= 0) & (tok < KV_LEN)
        safe_tok = tl.where(valid_tok, tok, 0)
        kv_base = safe_tok[:, None].to(tl.int64) * 512 + hkv * 256
        k0 = tl.load(kc_ptr + kv_base + d0[None, :], mask=valid_tok[:, None], other=0.0)
        k1 = tl.load(kc_ptr + kv_base + d1[None, :], mask=valid_tok[:, None], other=0.0)
        sc = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * s_log2
        causal = valid_tok[None, :] & (tok[None, :] <= q_pos[:, None])
        sc = tl.where(causal, sc, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(sc, axis=1))
        o_m = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.where(l_i > 0.0, tl.exp2(m_i - o_m), 0.0)
        p = tl.where(causal, tl.exp2(sc - o_m[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij
        p_f16 = p.to(tl.float16)
        v0 = tl.load(vc_ptr + kv_base + d0[None, :], mask=valid_tok[:, None], other=0.0)
        v1 = tl.load(vc_ptr + kv_base + d1[None, :], mask=valid_tok[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_f16, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_f16, v1)
    inv_l = 1.0 / tl.maximum(l_i, 1e-20)
    g_base = rt[:, None].to(tl.int64) * gate_stride + gate_off + rh[:, None].to(tl.int64) * 256
    g0 = tl.load(gate_ptr + g_base + d0[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    g1 = tl.load(gate_ptr + g_base + d1[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    tl.store(out_f16_ptr + q_base + d0[None, :], (acc0 * inv_l[:, None] * tl.sigmoid(g0)).to(tl.float16), mask=m_mask[:, None])
    tl.store(out_f16_ptr + q_base + d1[None, :], (acc1 * inv_l[:, None] * tl.sigmoid(g1)).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _i4_shared_silu_f16_kernel(gu_ptr, out_f16_ptr, T):
    t = tl.program_id(0)
    d = tl.arange(0, 512)
    g = tl.load(gu_ptr + t.to(tl.int64) * 1024 + d)
    u = tl.load(gu_ptr + t.to(tl.int64) * 1024 + 512 + d)
    tl.store(out_f16_ptr + t.to(tl.int64) * 512 + d, (g * tl.sigmoid(g) * u).to(tl.float16))


@triton.jit
def _i4_engram_gate_norm_prefill_kernel(
    key_ptr, streams_ptr, val_ptr, wk_ptr, wq_ptr, wc_ptr, raw_out_ptr, normed_out_ptr, T,
):
    s = tl.program_id(0)
    t = tl.program_id(1)
    d = tl.arange(0, 2048)
    ts_off = (t.to(tl.int64) * 4 + s) * 2048 + d
    k = tl.load(key_ptr + ts_off)
    q = tl.load(streams_ptr + ts_off)
    v = tl.load(val_ptr + t.to(tl.int64) * 2048 + d)
    wk = tl.load(wk_ptr + s * 2048 + d).to(tl.float32)
    wq = tl.load(wq_ptr + s * 2048 + d).to(tl.float32)
    wc = tl.load(wc_ptr + s * 2048 + d).to(tl.float32)
    kn = k * tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 2048.0) + 1e-6) * wk
    qn = q * tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 2048.0) + 1e-6) * wq
    dot = tl.sum(kn * qn, axis=0) * 0.02209708691207961
    root = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    sgn = tl.where(dot > 0.0, root, tl.where(dot < 0.0, -root, 0.0))
    gate = tl.sigmoid(sgn)
    raw = gate * v
    tl.store(raw_out_ptr + ts_off, raw)
    normed = raw * tl.rsqrt(tl.sum(raw * raw, axis=0) * (1.0 / 2048.0) + 1e-6) * wc
    tl.store(normed_out_ptr + ts_off, normed)


@triton.jit
def _i4_gdn_serial_short_kernel(q_ptr, k_ptr, v_ptr, beta_ptr, g_ptr, state_ptr, out_ptr, T, BV: tl.constexpr):
    """Exact FP32 serial recurrence for short prompts (T <= 32) with kh = h // 2."""
    h = tl.program_id(0)
    vb = tl.program_id(1)
    kh = h // 2
    v_offs = vb * BV + tl.arange(0, BV)
    k_offs = tl.arange(0, 128)
    s_base = h.to(tl.int64) * 16384 + v_offs[:, None].to(tl.int64) * 128 + k_offs[None, :]
    S = tl.load(state_ptr + s_base)
    for t in tl.range(0, T):
        q_t = tl.load(q_ptr + (t.to(tl.int64) * 16 + kh) * 128 + k_offs)
        k_t = tl.load(k_ptr + (t.to(tl.int64) * 16 + kh) * 128 + k_offs)
        v_t = tl.load(v_ptr + (t.to(tl.int64) * 32 + h) * 128 + v_offs)
        b_t = tl.load(beta_ptr + t * 32 + h)
        d_t = tl.exp(tl.load(g_ptr + t * 32 + h))
        S = S * d_t
        rec = tl.sum(S * k_t[None, :], axis=1)
        S = S + ((v_t - rec) * b_t)[:, None] * k_t[None, :]
        o_t = tl.sum(S * q_t[None, :], axis=1)
        tl.store(out_ptr + (t.to(tl.int64) * 32 + h) * 128 + v_offs, o_t)
    tl.store(state_ptr + s_base, S)


# ---------------------------------------------------------------------------
# Weight & State containers
# ---------------------------------------------------------------------------
@dataclass
class _HCWeights:
    hc_norm: torch.Tensor        # [8192] fp16
    down_q4: torch.Tensor        # [260 or 256, 256, 16] u8
    down_sc: torch.Tensor        # [260 or 256, 256] fp16
    up_q4: torch.Tensor          # [8192, 8, 16] u8
    up_sc: torch.Tensor          # [8192, 8] fp16


@dataclass
class _LayerWeights:
    idx: int
    is_qsa: bool
    attn_hc: _HCWeights
    mlp_hc: _HCWeights
    # GDN (30 layers)
    qkvz_q4: torch.Tensor | None = None
    qkvz_sc: torch.Tensor | None = None
    ab_f16_t: torch.Tensor | None = None   # [64, 2048] fp16 (0..31=a, 32..63=b)
    conv_w: torch.Tensor | None = None     # [8192, 4] fp32
    A_log: torch.Tensor | None = None      # [32] fp32
    dt_bias: torch.Tensor | None = None    # [32] fp32
    gdn_norm: torch.Tensor | None = None   # [128] fp16
    out_q4: torch.Tensor | None = None
    out_sc: torch.Tensor | None = None
    # QSA (10 layers) - merged qkvg [9216, 64, 16] = [Q(4096), K(512), V(512), Gate(4096)]
    qkv_q4: torch.Tensor | None = None
    qkv_sc: torch.Tensor | None = None
    qkvg_q4: torch.Tensor | None = None
    qkvg_sc: torch.Tensor | None = None
    q_norm: torch.Tensor | None = None     # [256] fp16
    k_norm: torch.Tensor | None = None     # [256] fp16
    o_q4: torch.Tensor | None = None
    o_sc: torch.Tensor | None = None
    # QSA SparseAttentionIndexer (token_budget=2048, compress_ratio=4)
    idx_qk_q4: torch.Tensor | None = None  # [640, 64, 16] u8
    idx_qk_sc: torch.Tensor | None = None  # [640, 64] fp16
    idx_q_norm: torch.Tensor | None = None # [128] fp16
    idx_k_norm: torch.Tensor | None = None # [128] fp16
    # MoE + Shared
    router_q4: torch.Tensor | None = None
    router_sc: torch.Tensor | None = None
    exp_gu_q4: torch.Tensor | None = None  # [256, 1024, 1024] u8
    exp_gu_sc: torch.Tensor | None = None  # [256, 1024, 64] fp16
    exp_dn_q4: torch.Tensor | None = None  # [256, 2048, 256] u8
    exp_dn_sc: torch.Tensor | None = None  # [256, 2048, 16] fp16
    sh_gu_q4: torch.Tensor | None = None   # [1024, 64, 16] u8
    sh_gu_sc: torch.Tensor | None = None   # [1024, 64] fp16
    sh_dn_q4: torch.Tensor | None = None   # [2048, 16, 16] u8
    sh_dn_sc: torch.Tensor | None = None   # [2048, 16] fp16
    sh_gate_f32: torch.Tensor | None = None  # [2048] fp32


@dataclass
class _PLEWeights:
    key_q4: torch.Tensor         # [8192, 64, 16] u8
    key_sc: torch.Tensor         # [8192, 64] fp16
    val_q4: torch.Tensor         # [2048, 64, 16] u8
    val_sc: torch.Tensor         # [2048, 64] fp16
    key_norm: torch.Tensor       # [4, 2048] fp16
    query_norm: torch.Tensor     # [4, 2048] fp16
    conv_norm: torch.Tensor      # [4, 2048] fp16
    conv_w: torch.Tensor         # [8192, 4] fp32


@dataclass
class _MTPWeights:
    enorm_w: torch.Tensor        # [2048] fp16
    hnorm_w: torch.Tensor        # [8192] fp16
    fc_emb_q4: torch.Tensor      # [2048, 64, 16] u8
    fc_emb_sc: torch.Tensor      # [2048, 64] fp16
    fc_hid_q4: torch.Tensor      # [2048, 64, 16] u8
    fc_hid_sc: torch.Tensor      # [2048, 64] fp16
    layer: _LayerWeights
    mixer_hc: _HCWeights
    lm_head_q4: torch.Tensor     # [V_draft, 64, 16] u8
    lm_head_sc: torch.Tensor     # [V_draft, 64] fp16
    d2t: torch.Tensor | None     # [V_draft] int64 or None
    vocab_size: int
    cos_cache: torch.Tensor      # [32768, 32] fp16
    sin_cache: torch.Tensor      # [32768, 32] fp16


@dataclass
class _DFlashLayerWeights:
    kv_q4: torch.Tensor          # [512, 64, 16] u8 (merged k_proj + v_proj for ctx)
    kv_sc: torch.Tensor          # [512, 64] fp16
    qkv_q4: torch.Tensor         # [2560, 64, 16] u8 (merged q_proj + k_proj + v_proj for block)
    qkv_sc: torch.Tensor         # [2560, 64] fp16
    q_norm: torch.Tensor         # [128] fp16
    k_norm: torch.Tensor         # [128] fp16
    k_norm_blk: torch.Tensor     # [128] fp16
    o_q4: torch.Tensor           # [2048, 64, 16] u8
    o_sc: torch.Tensor           # [2048, 64] fp16
    in_norm: torch.Tensor        # [2048] fp32
    post_norm: torch.Tensor      # [2048] fp32
    attn_conv_q4: torch.Tensor   # [512, 64, 16] u8
    attn_conv_sc: torch.Tensor   # [512, 64] fp16
    attn_pre_b0: torch.Tensor    # [2048] fp32
    attn_pre_b1: torch.Tensor    # [2048] fp32
    attn_fin_b0: torch.Tensor    # [2048] fp32
    attn_fin_b1: torch.Tensor    # [2048] fp32
    mlp_conv_q4: torch.Tensor    # [512, 64, 16] u8
    mlp_conv_sc: torch.Tensor    # [512, 64] fp16
    mlp_pre_b0: torch.Tensor     # [2048] fp32
    mlp_pre_b1: torch.Tensor     # [2048] fp32
    mlp_fin_b0: torch.Tensor     # [2048] fp32
    mlp_fin_b1: torch.Tensor     # [2048] fp32
    mlp_gu_q4: torch.Tensor      # [12288, 64, 16] u8
    mlp_gu_sc: torch.Tensor      # [12288, 64] fp16
    mlp_dn_q4: torch.Tensor      # [2048, 192, 16] u8
    mlp_dn_sc: torch.Tensor      # [2048, 192] fp16


@dataclass
class _DFlashWeights:
    fc_q4: torch.Tensor          # [2048, 320, 16] u8
    fc_sc: torch.Tensor          # [2048, 320] fp16
    hidden_norm: torch.Tensor    # [2048] fp32
    layers: list[_DFlashLayerWeights]
    norm_w: torch.Tensor         # [2048] fp32
    lm_head_q4: torch.Tensor     # [V_draft, 64, 16] u8
    lm_head_sc: torch.Tensor     # [V_draft, 64] fp16
    d2t: torch.Tensor | None     # [V_draft] int64
    vocab_size: int
    pred_cb: torch.Tensor        # [248320, 256] fp16
    succ_cb: torch.Tensor        # [248320, 256] fp16
    sel_hp_q4: torch.Tensor      # [256, 64, 16] u8
    sel_hp_sc: torch.Tensor      # [256, 64] fp16
    cos_cache: torch.Tensor      # [max_seq, 64] fp16
    sin_cache: torch.Tensor      # [max_seq, 64] fp16
    target_layer_ids: tuple[int, ...] = (19, 23, 27, 31, 35)
    mask_token_id: int = 248077
    block_size: int = 8
    slots: int = 7


class _EngramTableMmap:
    """Zero-copy mmap reader for the 20 GB FP8 E4M3FN Engram table with MADV_WILLNEED prefetch."""

    def __init__(self, model_dir: Path, device: torch.device, lib: ctypes.CDLL | None = None, on_gpu: bool = True):
        inits = _parse_onnx_initializers(model_dir / "engram.onnx")
        reader = _ExternalMmapReader(model_dir)
        self.multipliers = tuple(int(x) for x in reader.load_numpy(inits["model.ple.layer_multipliers"]).tolist())
        self.sizes = tuple(int(x) for x in reader.load_numpy(inits["model.ple.head_vocab_sizes"]).tolist())
        self.offsets = tuple(int(x) for x in reader.load_numpy(inits["model.ple.head_offsets"]).tolist())
        self._mults_np = np.array(self.multipliers, dtype=np.int64)
        self._sizes_np = np.array(self.sizes, dtype=np.int64)
        self._offsets_np = np.array(self.offsets, dtype=np.int64)
        self._lib = lib
        self.eos = int(reader.load_numpy(inits["model.ple.eos_token_id"]).item())
        self.weight_scale = float(reader.load_numpy(inits["model.ple.ngram_embedding.weight_scale"]).item())
        self.heads_per_ngram = 8
        reader.close()

        _, dims, _, ext = inits["model.ple.ngram_embedding.weight"]
        self.num_rows = int(dims[0])
        self.row_bytes = int(dims[1])  # 128 bytes/head -> 16 heads = 2048 bytes/token
        self.base_offset = int(ext.get("offset", 0))
        self.lut_gpu = _build_fp8_e4m3fn_lut(self.weight_scale, device)
        self.sizes_gpu = torch.tensor(self.sizes, dtype=torch.int64, device=device)
        self.offsets_gpu = torch.tensor(self.offsets, dtype=torch.int64, device=device)

        total_bytes = self.num_rows * self.row_bytes
        self.table_gpu: torch.Tensor | None = None
        self.on_gpu = False
        self._file = None
        self._mm = None
        self._mv = None

        if on_gpu and device.type == "cuda":
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                if free_b > total_bytes + 4 * (1024 ** 3):
                    tbl = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
                    chunk_b = 64 * 1024 * 1024
                    pin = torch.empty((chunk_b,), dtype=torch.uint8, device="cpu", pin_memory=True)
                    pin_mv = memoryview(pin.numpy())
                    with open(model_dir / ext["location"], "rb") as f:
                        f.seek(self.base_offset)
                        fd = f.fileno()
                        if hasattr(os, "posix_fadvise"):
                            try:
                                os.posix_fadvise(fd, self.base_offset, total_bytes, os.POSIX_FADV_SEQUENTIAL)
                            except OSError:
                                pass
                        pos = 0
                        prev_pos = -1
                        prev_len = 0
                        while pos < total_bytes:
                            n = min(chunk_b, total_bytes - pos)
                            got = f.readinto(pin_mv[:n])
                            if not got:
                                break
                            tbl[pos : pos + got].copy_(pin[:got], non_blocking=False)
                            if prev_pos >= 0 and hasattr(os, "posix_fadvise"):
                                try:
                                    os.posix_fadvise(fd, self.base_offset + prev_pos, prev_len, os.POSIX_FADV_DONTNEED)
                                except OSError:
                                    pass
                            prev_pos, prev_len = pos, got
                            pos += got
                        if prev_pos >= 0 and hasattr(os, "posix_fadvise"):
                            try:
                                os.posix_fadvise(fd, self.base_offset + prev_pos, prev_len, os.POSIX_FADV_DONTNEED)
                            except OSError:
                                pass
                    del pin_mv, pin
                    self.table_gpu = tbl
                    self.on_gpu = True
            except Exception:
                self.table_gpu = None
                self.on_gpu = False

        if not self.on_gpu:
            self._file = open(model_dir / ext["location"], "rb")
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._mv = memoryview(self._mm)
            self._u8_view = np.frombuffer(self._mm, dtype=np.uint8)
            self._base_addr = int(self._u8_view.ctypes.data)
            self._page_mask = ~(mmap.PAGESIZE - 1)
            self._libc = _get_libc()

    def prefetch_rows(self, token: int, context: tuple[int, int]) -> list[int]:
        rows = ngram_rows(
            token, context, eos=self.eos, multipliers=self.multipliers,
            sizes=self.sizes, offsets=self.offsets, heads_per_ngram=self.heads_per_ngram,
        )
        if self._libc is not None:
            ps = mmap.PAGESIZE
            pm = self._page_mask
            base = self._base_addr + self.base_offset
            rb = self.row_bytes
            for r in rows:
                addr = base + r * rb
                aligned = addr & pm
                self._libc.madvise(aligned, (addr - aligned) + rb, _MADV_WILLNEED)
        return rows

    def gather_batch_into(self, tokens: list[int], ctx_start: list[int], out_u8: np.ndarray) -> None:
        """Gather T tokens' 16x128 FP8 rows into preallocated uint8 buffer [T, 2048] via pure C."""
        T = len(tokens)
        if self._lib is not None:
            tok_arr = np.asarray(tokens, dtype=np.int64)
            self._lib.i4_gather_engram_host_c(
                self._base_addr + self.base_offset,
                tok_arr.ctypes.data,
                int(ctx_start[-2]),
                int(ctx_start[-1]),
                int(self.eos),
                self._mults_np.ctypes.data,
                self._sizes_np.ctypes.data,
                self._offsets_np.ctypes.data,
                out_u8.ctypes.data,
                T,
            )
            return
        all_rows: list[list[int]] = []
        c0, c1 = ctx_start[-2], ctx_start[-1]
        for tok in tokens:
            rows = ngram_rows(
                tok, (c0, c1), eos=self.eos, multipliers=self.multipliers,
                sizes=self.sizes, offsets=self.offsets, heads_per_ngram=self.heads_per_ngram,
            )
            all_rows.append(rows)
            c0, c1 = c1, tok
        mv = self._mv
        bo = self.base_offset
        rb = self.row_bytes
        for t, rows in enumerate(all_rows):
            dst = out_u8[t]
            for h, r in enumerate(rows):
                off = bo + r * rb
                dst[h * rb : (h + 1) * rb] = mv[off : off + rb]

    def close(self) -> None:
        if self._mv is not None:
            self._mv.release()
            self._mv = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None


# ---------------------------------------------------------------------------
# Engine State
# ---------------------------------------------------------------------------
@dataclass
class _EngineState:
    max_seq: int
    device: torch.device
    # GDN states (30 layers indexed 0..29)
    rec_states: list[torch.Tensor] = field(default_factory=list)   # [32, 128, 128] fp32
    conv_states: list[torch.Tensor] = field(default_factory=list)  # [3, 8192] fp32
    # Deferred-commit history for GDN (30 layers)
    conv_hist: list[torch.Tensor] = field(default_factory=list)    # [4, 8192] fp32
    k_prev: list[torch.Tensor] = field(default_factory=list)       # [4, 16, 128] fp32
    v_prev: list[torch.Tensor] = field(default_factory=list)       # [4, 32, 128] fp32
    beta_prev: list[torch.Tensor] = field(default_factory=list)    # [4, 32] fp32
    g_prev: list[torch.Tensor] = field(default_factory=list)       # [4, 32] fp32
    # QSA dense FP16 KV caches + SparseAttentionIndexer K caches (10 layers indexed 0..9)
    k_caches: list[torch.Tensor] = field(default_factory=list)     # [max_seq, 2, 256] fp16
    v_caches: list[torch.Tensor] = field(default_factory=list)     # [max_seq, 2, 256] fp16
    idx_k_caches: list[torch.Tensor] = field(default_factory=list) # [max_seq, 128] fp16
    idx_k_grp_caches: list[torch.Tensor] = field(default_factory=list) # [(max_seq+3)//4, 128] fp16
    # Layer-1 PLE dilation=3 conv history
    ple_hist: torch.Tensor | None = None       # [9, 8192] fp32
    ple_hist_prev: torch.Tensor | None = None  # [4, 8192] fp32
    # MTP 1-layer QSA KV cache
    mtp_k_cache: torch.Tensor | None = None    # [max_seq, 2, 256] fp16
    mtp_v_cache: torch.Tensor | None = None    # [max_seq, 2, 256] fp16
    # DFlash2 5-layer context KV cache
    dfl_k_caches: list[torch.Tensor] = field(default_factory=list)  # 5x [max_seq, 2, 128] fp16
    dfl_v_caches: list[torch.Tensor] = field(default_factory=list)  # 5x [max_seq, 2, 128] fp16
    # Position & Engram context
    seq_len: int = 0
    engram_ctx: list[int] = field(default_factory=list)

    @classmethod
    def create(cls, max_seq: int, device: torch.device, eos_id: int, with_mtp: bool = True, with_dflash: bool = False) -> "_EngineState":
        st = cls(max_seq=max_seq, device=device, engram_ctx=[eos_id, eos_id])
        for _ in range(30):
            st.rec_states.append(torch.zeros((32, 128, 128), dtype=torch.float32, device=device))
            st.conv_states.append(torch.zeros((3, 8192), dtype=torch.float32, device=device))
            st.conv_hist.append(torch.zeros((8, 8192), dtype=torch.float32, device=device))
            st.k_prev.append(torch.zeros((8, 16, 128), dtype=torch.float32, device=device))
            st.v_prev.append(torch.zeros((8, 32, 128), dtype=torch.float32, device=device))
            st.beta_prev.append(torch.zeros((8, 32), dtype=torch.float32, device=device))
            st.g_prev.append(torch.zeros((8, 32), dtype=torch.float32, device=device))
        for _ in range(10):
            st.k_caches.append(torch.zeros((max_seq, 2, 256), dtype=torch.float16, device=device))
            st.v_caches.append(torch.zeros((max_seq, 2, 256), dtype=torch.float16, device=device))
            st.idx_k_caches.append(torch.zeros((max_seq, 128), dtype=torch.float16, device=device))
            st.idx_k_grp_caches.append(torch.zeros(((max_seq + 3) // 4, 128), dtype=torch.float16, device=device))
        st.ple_hist = torch.zeros((9, 8192), dtype=torch.float32, device=device)
        st.ple_hist_prev = torch.zeros((8, 8192), dtype=torch.float32, device=device)
        if with_mtp:
            st.mtp_k_cache = torch.zeros((max_seq, 2, 256), dtype=torch.float16, device=device)
            st.mtp_v_cache = torch.zeros((max_seq, 2, 256), dtype=torch.float16, device=device)
        if with_dflash:
            for _ in range(5):
                st.dfl_k_caches.append(torch.zeros((max_seq, 2, 128), dtype=torch.float16, device=device))
                st.dfl_v_caches.append(torch.zeros((max_seq, 2, 128), dtype=torch.float16, device=device))
        return st

    def reset(self, eos_id: int) -> None:
        for i in range(30):
            self.rec_states[i].zero_()
            self.conv_states[i].zero_()
        self.ple_hist.zero_()
        self.seq_len = 0
        self.engram_ctx = [eos_id, eos_id]


# ---------------------------------------------------------------------------
# Main Native AMD INT4-gs32 Engine
# ---------------------------------------------------------------------------
class AmdInt4Gs32Engine:
    """High-performance native HIP engine for INT4-gs32 hybrid GDN/QSA/MoE models + MTP."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        mtp_onnx: str | Path | None = None,
        dflash_onnx: str | Path | None = None,
        max_seq: int = 4096,
        device: str = "cuda",
    ):
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.max_seq = int(max_seq)
        self.lib = _load_int4_gs32_hip_lib()
        self._graph_stream = torch.cuda.Stream(device=self.device)

        # Load target weights
        self._load_target_weights()
        # Open 20 GB FP8 Engram mmap table (with pure-C host gather!)
        self.engram = _EngramTableMmap(self.model_dir, self.device, lib=self.lib)
        # Optional MTP v64k draft head
        self.mtp: _MTPWeights | None = None
        if mtp_onnx is not None:
            self._load_mtp_weights(Path(mtp_onnx))
        # Optional DFlash2 v64k block-diffusion drafter
        self.dflash: _DFlashWeights | None = None
        self._dfl_tap_after_layer: dict[int, int] = {}
        if dflash_onnx is not None:
            self._load_dflash_weights(Path(dflash_onnx))

        # Preallocate persistent decode / verify / draft scratch buffers (for HIP Graphs!)
        self._init_decode_scratch()
        # Cached HIP Graphs keyed by (T, state_ptr_key)
        self._graph_t1: tuple[torch.cuda.CUDAGraph, _EngineState] | None = None
        self._graph_t1_long: tuple[torch.cuda.CUDAGraph, _EngineState] | None = None
        self._verify_graphs: dict[int, tuple[torch.cuda.CUDAGraph, _EngineState]] = {}
        self._verify_graphs_long: dict[int, tuple[torch.cuda.CUDAGraph, _EngineState]] = {}
        self._draft_graph: tuple[torch.cuda.CUDAGraph, _EngineState] | None = None
        self._kv_only_graph: tuple[torch.cuda.CUDAGraph, _EngineState] | None = None
        self._dflash_graphs: dict[int, tuple[torch.cuda.CUDAGraph, _EngineState]] = {}
        self._dflash_graphs_long: dict[int, tuple[torch.cuda.CUDAGraph, _EngineState]] = {}
        self._prefill_bufs: dict[int, dict[str, torch.Tensor]] = {}
        self._state = _EngineState.create(
            self.max_seq, self.device, self.engram.eos,
            with_mtp=(self.mtp is not None), with_dflash=(self.dflash is not None),
        )
        self.load_seconds = time.perf_counter() - t0

    def _load_hc(self, inits: dict, reader: _ExternalMmapReader, prefix: str, has_inj: bool) -> _HCWeights:
        dn = f"{prefix}.input_mix_down_block_inject" if has_inj else f"{prefix}.input_mix_weight_down"
        # Target uses ".MatMul.weight_Q4", MTP uses ".weight_Q4"
        def _k(base: str, suf: str) -> str:
            c1 = f"{base}.MatMul.{suf}"
            return c1 if c1 in inits else f"{base}.{suf}"
        up_q4 = reader.load_gpu(inits[_k(f"{prefix}.input_mix_weight_up", "weight_Q4")], self.device)
        up_sc = reader.load_gpu(inits[_k(f"{prefix}.input_mix_weight_up", "weight_scales")], self.device)
        # Pre-transpose [4, 2048, 8, 16] -> [2048, 4, 8, 16] for contiguous 512B/64B per-column warp loads!
        up_q4 = up_q4.view(4, 2048, 8, 16).permute(1, 0, 2, 3).contiguous()
        up_sc = up_sc.view(4, 2048, 8).permute(1, 0, 2).contiguous()
        return _HCWeights(
            hc_norm=reader.load_gpu(inits[f"{prefix}.hc_norm.weight"], self.device),
            down_q4=reader.load_gpu(inits[_k(dn, "weight_Q4")], self.device),
            down_sc=reader.load_gpu(inits[_k(dn, "weight_scales")], self.device),
            up_q4=up_q4,
            up_sc=up_sc,
        )

    def _load_target_weights(self) -> None:
        # 1. Embedding table [248320, 2048] fp16
        emb_inits = _parse_onnx_initializers(self.model_dir / "embedding.onnx")
        emb_reader = _ExternalMmapReader(self.model_dir)
        self.embed_w = emb_reader.load_gpu(emb_inits["model.embed_tokens.weight"], self.device)
        self.vocab_size = int(self.embed_w.shape[0])
        emb_reader.close()

        # 2. Text transformer + lm_head
        inits = _parse_onnx_initializers(self.model_dir / "text.onnx")
        reader = _ExternalMmapReader(self.model_dir)

        # Slice cos/sin caches to max_seq + 64 to keep VRAM tidy
        cos_np = np.array(reader.load_numpy(inits["cos_cache"])[: self.max_seq + 64], copy=True)
        sin_np = np.array(reader.load_numpy(inits["sin_cache"])[: self.max_seq + 64], copy=True)
        self.cos_cache = torch.from_numpy(cos_np).to(self.device).contiguous()
        self.sin_cache = torch.from_numpy(sin_np).to(self.device).contiguous()
        del cos_np, sin_np

        self.layers: list[_LayerWeights] = []
        self._gdn_layer_map: dict[int, int] = {}
        self._qsa_layer_map: dict[int, int] = {}
        g_idx = q_idx = 0
        for i in range(40):
            p = f"model.layers.{i}"
            is_qsa = (i % 4 == 3)
            lw = _LayerWeights(
                idx=i,
                is_qsa=is_qsa,
                attn_hc=self._load_hc(inits, reader, f"{p}.attn_hyper_connection", True),
                mlp_hc=self._load_hc(inits, reader, f"{p}.mlp_hyper_connection", True),
                router_q4=reader.load_gpu(inits[f"{p}.moe.router.MatMul.weight_Q4"], self.device),
                router_sc=reader.load_gpu(inits[f"{p}.moe.router.MatMul.weight_scales"], self.device),
                exp_gu_q4=reader.load_gpu(inits[f"{p}.moe.experts.gate_up_proj.qweight"], self.device),
                exp_gu_sc=reader.load_gpu(inits[f"{p}.moe.experts.gate_up_proj.scales"], self.device),
                exp_dn_q4=reader.load_gpu(inits[f"{p}.moe.experts.down_proj.qweight"], self.device),
                exp_dn_sc=reader.load_gpu(inits[f"{p}.moe.experts.down_proj.scales"], self.device),
                sh_gu_q4=reader.load_gpu(inits[f"{p}.mlp.gate_up_proj.MatMul.input_1_Q4"], self.device),
                sh_gu_sc=reader.load_gpu(inits[f"{p}.mlp.gate_up_proj.MatMul.input_1_scales"], self.device),
                sh_dn_q4=reader.load_gpu(inits[f"{p}.mlp.down_proj.MatMul.weight_Q4"], self.device),
                sh_dn_sc=reader.load_gpu(inits[f"{p}.mlp.down_proj.MatMul.weight_scales"], self.device),
                sh_gate_f32=torch.from_numpy(
                    _dequant_i4_row_fp32(
                        reader.load_numpy(inits[f"{p}.shared_expert_gate.MatMul.weight_Q4"]),
                        reader.load_numpy(inits[f"{p}.shared_expert_gate.MatMul.weight_scales"]),
                    )
                ).to(self.device).contiguous(),
            )
            if is_qsa:
                self._qsa_layer_map[i] = q_idx
                q_idx += 1
                qkv_q4 = reader.load_gpu(inits[f"{p}.attn.qkv_proj.MatMul.weight_Q4"], self.device)
                qkv_sc = reader.load_gpu(inits[f"{p}.attn.qkv_proj.MatMul.weight_scales"], self.device)
                gate_q4 = reader.load_gpu(inits[f"{p}.attn.gate_proj.MatMul.weight_Q4"], self.device)
                gate_sc = reader.load_gpu(inits[f"{p}.attn.gate_proj.MatMul.weight_scales"], self.device)
                lw.qkvg_q4 = torch.cat([qkv_q4, gate_q4], dim=0).contiguous()
                lw.qkvg_sc = torch.cat([qkv_sc, gate_sc], dim=0).contiguous()
                del qkv_q4, qkv_sc, gate_q4, gate_sc
                lw.q_norm = reader.load_gpu(inits[f"{p}.attn.q_norm.layernorm.weight"], self.device)
                lw.k_norm = reader.load_gpu(inits[f"{p}.attn.k_norm.layernorm.weight"], self.device)
                lw.o_q4 = reader.load_gpu(inits[f"{p}.attn.o_proj.MatMul.weight_Q4"], self.device)
                lw.o_sc = reader.load_gpu(inits[f"{p}.attn.o_proj.MatMul.weight_scales"], self.device)
                idx_p = f"{p}.attn.indexer"
                if f"{idx_p}.index_qk_proj.MatMul.weight_Q4" in inits:
                    lw.idx_qk_q4 = reader.load_gpu(inits[f"{idx_p}.index_qk_proj.MatMul.weight_Q4"], self.device)
                    lw.idx_qk_sc = reader.load_gpu(inits[f"{idx_p}.index_qk_proj.MatMul.weight_scales"], self.device)
                    lw.idx_q_norm = reader.load_gpu(inits[f"{idx_p}.q_norm.weight"], self.device)
                    lw.idx_k_norm = reader.load_gpu(inits[f"{idx_p}.k_norm.weight"], self.device)
            else:
                self._gdn_layer_map[i] = g_idx
                g_idx += 1
                lw.qkvz_q4 = reader.load_gpu(inits[f"{p}.linear_attn.qkv_z_proj.MatMul.weight_Q4"], self.device)
                lw.qkvz_sc = reader.load_gpu(inits[f"{p}.linear_attn.qkv_z_proj.MatMul.weight_scales"], self.device)
                ab_np = reader.load_numpy(inits[f"{p}.linear_attn.a_b_proj.MatMul.weight"])  # [2048, 64]
                lw.ab_f16_t = torch.from_numpy(np.ascontiguousarray(ab_np.T)).to(self.device)  # [64, 2048]
                del ab_np
                cw_np = reader.load_numpy(inits[f"{p}.linear_attn.conv1d.weight"]).reshape(8192, 4).astype(np.float32)
                lw.conv_w = torch.from_numpy(np.ascontiguousarray(cw_np)).to(self.device)
                del cw_np
                lw.A_log = reader.load_gpu(inits[f"{p}.linear_attn.A_log"], self.device, dtype=torch.float32)
                lw.dt_bias = reader.load_gpu(inits[f"{p}.linear_attn.dt_bias"], self.device, dtype=torch.float32)
                lw.gdn_norm = reader.load_gpu(inits[f"{p}.linear_attn.norm.weight"], self.device)
                lw.out_q4 = reader.load_gpu(inits[f"{p}.linear_attn.out_proj.MatMul.weight_Q4"], self.device)
                lw.out_sc = reader.load_gpu(inits[f"{p}.linear_attn.out_proj.MatMul.weight_scales"], self.device)
            self.layers.append(lw)

        # Layer 1 PLE / Engram weights
        ple_cw = reader.load_numpy(inits["model.layers.1.ple.conv1d.weight"]).reshape(8192, 4).astype(np.float32)
        self.ple = _PLEWeights(
            key_q4=reader.load_gpu(inits["model.layers.1.ple.key_proj.MatMul.weight_Q4"], self.device),
            key_sc=reader.load_gpu(inits["model.layers.1.ple.key_proj.MatMul.weight_scales"], self.device),
            val_q4=reader.load_gpu(inits["model.layers.1.ple.value_proj.MatMul.weight_Q4"], self.device),
            val_sc=reader.load_gpu(inits["model.layers.1.ple.value_proj.MatMul.weight_scales"], self.device),
            key_norm=reader.load_gpu(inits["model.layers.1.ple.key_norm_scale"], self.device),
            query_norm=reader.load_gpu(inits["model.layers.1.ple.query_norm_scale"], self.device),
            conv_norm=reader.load_gpu(inits["model.layers.1.ple.conv_norm_scale"], self.device),
            conv_w=torch.from_numpy(np.ascontiguousarray(ple_cw)).to(self.device),
        )

        # Final HC & lm_head
        self.final_hc = self._load_hc(inits, reader, "model.layers.40.final_hyper_connection", False)
        self.lm_head_q4 = reader.load_gpu(inits["lm_head.MatMul.weight_Q4"], self.device)
        self.lm_head_sc = reader.load_gpu(inits["lm_head.MatMul.weight_scales"], self.device)
        reader.close()

    def _load_mtp_weights(self, mtp_onnx: Path) -> None:
        inits = _parse_onnx_initializers(mtp_onnx)
        reader = _ExternalMmapReader(mtp_onnx.parent)
        mtp_qkv_q4 = reader.load_gpu(inits["attn.qkv_proj.weight_Q4"], self.device)
        mtp_qkv_sc = reader.load_gpu(inits["attn.qkv_proj.weight_scales"], self.device)
        mtp_gate_q4 = reader.load_gpu(inits["attn.gate_proj.weight_Q4"], self.device)
        mtp_gate_sc = reader.load_gpu(inits["attn.gate_proj.weight_scales"], self.device)
        lw = _LayerWeights(
            idx=40,
            is_qsa=True,
            attn_hc=self._load_hc(inits, reader, "attn_hyper_connection", True),
            mlp_hc=self._load_hc(inits, reader, "mlp_hyper_connection", True),
            qkv_q4=mtp_qkv_q4,
            qkv_sc=mtp_qkv_sc,
            qkvg_q4=torch.cat([mtp_qkv_q4, mtp_gate_q4], dim=0).contiguous(),
            qkvg_sc=torch.cat([mtp_qkv_sc, mtp_gate_sc], dim=0).contiguous(),
            q_norm=reader.load_gpu(inits["attn.q_norm.weight"], self.device),
            k_norm=reader.load_gpu(inits["attn.k_norm.weight"], self.device),
            o_q4=reader.load_gpu(inits["attn.o_proj.weight_Q4"], self.device),
            o_sc=reader.load_gpu(inits["attn.o_proj.weight_scales"], self.device),
            router_q4=reader.load_gpu(inits["moe.router.weight_Q4"], self.device),
            router_sc=reader.load_gpu(inits["moe.router.weight_scales"], self.device),
            exp_gu_q4=reader.load_gpu(inits["moe.experts.gate_up_proj.qweight"], self.device),
            exp_gu_sc=reader.load_gpu(inits["moe.experts.gate_up_proj.scales"], self.device),
            exp_dn_q4=reader.load_gpu(inits["moe.experts.down_proj.qweight"], self.device),
            exp_dn_sc=reader.load_gpu(inits["moe.experts.down_proj.scales"], self.device),
            sh_gu_q4=reader.load_gpu(inits["mlp.gate_up_proj.weight_Q4"], self.device),
            sh_gu_sc=reader.load_gpu(inits["mlp.gate_up_proj.weight_scales"], self.device),
            sh_dn_q4=reader.load_gpu(inits["mlp.down_proj.weight_Q4"], self.device),
            sh_dn_sc=reader.load_gpu(inits["mlp.down_proj.weight_scales"], self.device),
            sh_gate_f32=torch.from_numpy(
                _dequant_i4_row_fp32(
                    reader.load_numpy(inits["shared_expert_gate.weight_Q4"]),
                    reader.load_numpy(inits["shared_expert_gate.weight_scales"]),
                )
            ).to(self.device).contiguous(),
        )
        lm_q4 = reader.load_gpu(inits["lm_head.MatMul.weight_Q4"], self.device)
        lm_sc = reader.load_gpu(inits["lm_head.MatMul.weight_scales"], self.device)
        d2t = reader.load_gpu(inits["vocab.d2t"], self.device, dtype=torch.int64) if "vocab.d2t" in inits else None
        cos_np = reader.load_numpy(inits["cos_cache"])[: self.max_seq + 64]
        sin_np = reader.load_numpy(inits["sin_cache"])[: self.max_seq + 64]
        self.mtp = _MTPWeights(
            enorm_w=reader.load_gpu(inits["pre_fc_norm_embedding.weight"], self.device),
            hnorm_w=reader.load_gpu(inits["pre_fc_norm_hidden.weight"], self.device),
            fc_emb_q4=reader.load_gpu(inits["fc_embedding.weight_Q4"], self.device),
            fc_emb_sc=reader.load_gpu(inits["fc_embedding.weight_scales"], self.device),
            fc_hid_q4=reader.load_gpu(inits["fc_hidden.weight_Q4"], self.device),
            fc_hid_sc=reader.load_gpu(inits["fc_hidden.weight_scales"], self.device),
            layer=lw,
            mixer_hc=self._load_hc(inits, reader, "hyper_connection_mixer", False),
            lm_head_q4=lm_q4,
            lm_head_sc=lm_sc,
            d2t=d2t,
            vocab_size=int(lm_q4.shape[0]),
            cos_cache=torch.from_numpy(cos_np.copy()).to(self.device).contiguous(),
            sin_cache=torch.from_numpy(sin_np.copy()).to(self.device).contiguous(),
        )
        reader.close()

    def _load_dflash_weights(self, dflash_onnx: Path) -> None:
        meta_path = Path(str(dflash_onnx) + ".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        tap_ids = tuple(int(x) for x in meta.get("target_layer_ids", [19, 23, 27, 31, 35]))
        mask_id = int(meta.get("mask_token_id", 248077))
        block_size = int(meta.get("block", 8))
        slots = int(meta.get("slots", 7))

        inits = _parse_onnx_initializers(dflash_onnx)
        reader = _ExternalMmapReader(dflash_onnx.parent)
        dfl_layers: list[_DFlashLayerWeights] = []
        for l in range(5):
            p = f"l{l}."
            q_q4 = reader.load_gpu(inits[f"{p}q_proj.weight_Q4"], self.device)
            q_sc = reader.load_gpu(inits[f"{p}q_proj.weight_scales"], self.device)
            k_q4 = reader.load_gpu(inits[f"{p}k_proj.weight_Q4"], self.device)
            k_sc = reader.load_gpu(inits[f"{p}k_proj.weight_scales"], self.device)
            v_q4 = reader.load_gpu(inits[f"{p}v_proj.weight_Q4"], self.device)
            v_sc = reader.load_gpu(inits[f"{p}v_proj.weight_scales"], self.device)
            kv_q4 = torch.cat([k_q4, v_q4], dim=0).contiguous()
            kv_sc = torch.cat([k_sc, v_sc], dim=0).contiguous()
            qkv_q4 = torch.cat([q_q4, k_q4, v_q4], dim=0).contiguous()
            qkv_sc = torch.cat([q_sc, k_sc, v_sc], dim=0).contiguous()
            del q_q4, q_sc, k_q4, k_sc, v_q4, v_sc
            dfl_layers.append(
                _DFlashLayerWeights(
                    kv_q4=kv_q4,
                    kv_sc=kv_sc,
                    qkv_q4=qkv_q4,
                    qkv_sc=qkv_sc,
                    q_norm=reader.load_gpu(inits[f"{p}q_norm.weight"], self.device),
                    k_norm=reader.load_gpu(inits[f"{p}k_norm.weight"], self.device),
                    k_norm_blk=reader.load_gpu(inits[f"{p}k_norm_blk.weight"], self.device),
                    o_q4=reader.load_gpu(inits[f"{p}o_proj.weight_Q4"], self.device),
                    o_sc=reader.load_gpu(inits[f"{p}o_proj.weight_scales"], self.device),
                    in_norm=reader.load_gpu(inits[f"{p}input_layernorm.weight"], self.device, dtype=torch.float32),
                    post_norm=reader.load_gpu(inits[f"{p}post_attention_layernorm.weight"], self.device, dtype=torch.float32),
                    attn_conv_q4=reader.load_gpu(inits[f"{p}attn_conv.kernel_projection.weight_Q4"], self.device),
                    attn_conv_sc=reader.load_gpu(inits[f"{p}attn_conv.kernel_projection.weight_scales"], self.device),
                    attn_pre_b0=reader.load_gpu(inits[f"{p}attn_conv.pre.base0"], self.device, dtype=torch.float32),
                    attn_pre_b1=reader.load_gpu(inits[f"{p}attn_conv.pre.base1"], self.device, dtype=torch.float32),
                    attn_fin_b0=reader.load_gpu(inits[f"{p}attn_conv.fin.base0"], self.device, dtype=torch.float32),
                    attn_fin_b1=reader.load_gpu(inits[f"{p}attn_conv.fin.base1"], self.device, dtype=torch.float32),
                    mlp_conv_q4=reader.load_gpu(inits[f"{p}mlp_conv.kernel_projection.weight_Q4"], self.device),
                    mlp_conv_sc=reader.load_gpu(inits[f"{p}mlp_conv.kernel_projection.weight_scales"], self.device),
                    mlp_pre_b0=reader.load_gpu(inits[f"{p}mlp_conv.pre.base0"], self.device, dtype=torch.float32),
                    mlp_pre_b1=reader.load_gpu(inits[f"{p}mlp_conv.pre.base1"], self.device, dtype=torch.float32),
                    mlp_fin_b0=reader.load_gpu(inits[f"{p}mlp_conv.fin.base0"], self.device, dtype=torch.float32),
                    mlp_fin_b1=reader.load_gpu(inits[f"{p}mlp_conv.fin.base1"], self.device, dtype=torch.float32),
                    mlp_gu_q4=reader.load_gpu(inits[f"{p}mlp.gate_up_proj.weight_Q4"], self.device),
                    mlp_gu_sc=reader.load_gpu(inits[f"{p}mlp.gate_up_proj.weight_scales"], self.device),
                    mlp_dn_q4=reader.load_gpu(inits[f"{p}mlp.down_proj.weight_Q4"], self.device),
                    mlp_dn_sc=reader.load_gpu(inits[f"{p}mlp.down_proj.weight_scales"], self.device),
                )
            )
        lm_q4 = reader.load_gpu(inits["lm_head.MatMul.weight_Q4"], self.device)
        lm_sc = reader.load_gpu(inits["lm_head.MatMul.weight_scales"], self.device)
        d2t = reader.load_gpu(inits["vocab.d2t"], self.device, dtype=torch.int64) if "vocab.d2t" in inits else None
        cos_np = reader.load_numpy(inits["cos_cache"])[: self.max_seq + 64]
        sin_np = reader.load_numpy(inits["sin_cache"])[: self.max_seq + 64]
        self.dflash = _DFlashWeights(
            fc_q4=reader.load_gpu(inits["fc.weight_Q4"], self.device),
            fc_sc=reader.load_gpu(inits["fc.weight_scales"], self.device),
            hidden_norm=reader.load_gpu(inits["hidden_norm.weight"], self.device, dtype=torch.float32),
            layers=dfl_layers,
            norm_w=reader.load_gpu(inits["norm.weight"], self.device, dtype=torch.float32),
            lm_head_q4=lm_q4,
            lm_head_sc=lm_sc,
            d2t=d2t,
            vocab_size=int(lm_q4.shape[0]),
            pred_cb=reader.load_gpu(inits["selector.predecessor_codebook"], self.device),
            succ_cb=reader.load_gpu(inits["selector.successor_codebook"], self.device),
            sel_hp_q4=reader.load_gpu(inits["selector.hidden_projection.weight_Q4"], self.device),
            sel_hp_sc=reader.load_gpu(inits["selector.hidden_projection.weight_scales"], self.device),
            cos_cache=torch.from_numpy(cos_np.copy()).to(self.device).contiguous(),
            sin_cache=torch.from_numpy(sin_np.copy()).to(self.device).contiguous(),
            target_layer_ids=tap_ids,
            mask_token_id=mask_id,
            block_size=block_size,
            slots=slots,
        )
        # Tap after layer L is exact `streams` right after layer L+1's attn_hc injects layer L's MLP delta!
        self._dfl_tap_after_layer = {L + 1: idx for idx, L in enumerate(tap_ids)}
        reader.close()

    def _init_decode_scratch(self) -> None:
        dev = self.device
        TMAX = 8
        # Packed persistent graph metadata I/O buffers (single async H2D copy -> ZERO per-step .fill_() launches!)
        # Layout: [0..7]=tok_ids, [8..9]=engram_ctx, [10]=pos0, [11]=prev_n,
        #         [12]=dfl_ctx_pos0, [13]=dfl_anchor_pos, [14]=dfl_anchor_id, [15]=mtp_tok_in, [16]=mtp_pos_in
        self._d_meta = torch.zeros((18,), dtype=torch.int32, device=dev)
        self._h_meta_pin = torch.zeros((18,), dtype=torch.int32, device="cpu", pin_memory=True)
        self._h_meta_np = self._h_meta_pin.numpy()
        self._d_tok_ids = self._d_meta[0:TMAX]
        self._d_engram_ctx = self._d_meta[8:10]
        self._d_pos0 = self._d_meta[10:11]
        self._d_prev_n = self._d_meta[11:12]
        self._h_engram_ctx_pin = self._h_meta_pin[8:10]
        self._d_engram_u8 = torch.zeros((TMAX, 2048), dtype=torch.uint8, device=dev)
        self._h_engram_pin = torch.zeros((TMAX, 2048), dtype=torch.uint8, device="cpu", pin_memory=True)
        self._h_tok_pin = self._h_meta_pin[0:TMAX]
        self._h_out_tok_pin = torch.zeros((TMAX,), dtype=torch.int32, device="cpu", pin_memory=True)
        self._h_draft_out_pin = torch.zeros((2,), dtype=torch.float32, device="cpu", pin_memory=True)  # [tok_bits, prob]

        # Target transformer activations (max T=4)
        self._streams = torch.zeros((TMAX, 8192), dtype=torch.float32, device=dev)
        self._norm = torch.zeros((TMAX, 8192), dtype=torch.float32, device=dev)
        self._down_act = torch.zeros((TMAX, 256), dtype=torch.float32, device=dev)
        self._inj = torch.zeros((TMAX, 4), dtype=torch.float32, device=dev)
        self._mixed = torch.zeros((TMAX, 2048), dtype=torch.float32, device=dev)
        self._delta = torch.zeros((TMAX, 2048), dtype=torch.float32, device=dev)

        # Quantized Q8_1 scratch (supports up to K=8192 -> 256 groups, or 32 routes x 512 -> 16 groups)
        self._qi_8k = torch.zeros((TMAX, 256, 8), dtype=torch.int32, device=dev)
        self._sc_8k = torch.zeros((TMAX, 256), dtype=torch.float32, device=dev)
        self._sm_8k = torch.zeros((TMAX, 256), dtype=torch.float32, device=dev)
        self._qi_256 = torch.zeros((TMAX, 8, 8), dtype=torch.int32, device=dev)
        self._sc_256 = torch.zeros((TMAX, 8), dtype=torch.float32, device=dev)
        self._sm_256 = torch.zeros((TMAX, 8), dtype=torch.float32, device=dev)
        self._qi_2k = torch.zeros((TMAX, 64, 8), dtype=torch.int32, device=dev)
        self._sc_2k = torch.zeros((TMAX, 64), dtype=torch.float32, device=dev)
        self._sm_2k = torch.zeros((TMAX, 64), dtype=torch.float32, device=dev)
        self._qi_4k = torch.zeros((TMAX, 128, 8), dtype=torch.int32, device=dev)
        self._sc_4k = torch.zeros((TMAX, 128), dtype=torch.float32, device=dev)
        self._sm_4k = torch.zeros((TMAX, 128), dtype=torch.float32, device=dev)
        self._qi_moe = torch.zeros((TMAX * 9, 16, 8), dtype=torch.int32, device=dev)
        self._sc_moe = torch.zeros((TMAX * 9, 16), dtype=torch.float32, device=dev)
        self._sm_moe = torch.zeros((TMAX * 9, 16), dtype=torch.float32, device=dev)
        self._qi_sh = torch.zeros((TMAX, 16, 8), dtype=torch.int32, device=dev)
        self._sc_sh = torch.zeros((TMAX, 16), dtype=torch.float32, device=dev)
        self._sm_sh = torch.zeros((TMAX, 16), dtype=torch.float32, device=dev)

        # PLE scratch
        self._engram_f32 = torch.zeros((TMAX, 2048), dtype=torch.float32, device=dev)
        self._ple_key = torch.zeros((TMAX, 8192), dtype=torch.float32, device=dev)
        self._ple_val = torch.zeros((TMAX, 2048), dtype=torch.float32, device=dev)
        self._ple_raw = torch.zeros((TMAX, 8192), dtype=torch.float32, device=dev)
        self._ple_normed = torch.zeros((TMAX, 8192), dtype=torch.float32, device=dev)

        # GDN scratch
        self._qkvz = torch.zeros((TMAX, 12288), dtype=torch.float32, device=dev)
        self._gdn_q = torch.zeros((TMAX, 16, 128), dtype=torch.float32, device=dev)
        self._gdn_k = torch.zeros((TMAX, 16, 128), dtype=torch.float32, device=dev)
        self._gdn_v = torch.zeros((TMAX, 32, 128), dtype=torch.float32, device=dev)
        self._gdn_beta = torch.zeros((TMAX, 32), dtype=torch.float32, device=dev)
        self._gdn_g = torch.zeros((TMAX, 32), dtype=torch.float32, device=dev)
        self._gdn_core = torch.zeros((TMAX, 32, 128), dtype=torch.float32, device=dev)
        self._gdn_gated = torch.zeros((TMAX, 4096), dtype=torch.float32, device=dev)

        # QSA scratch (merged qkvg [T, 9216] = [Q(4096), K(512), V(512), Gate(4096)])
        self._qsa_qkvg = torch.zeros((TMAX, 9216), dtype=torch.float32, device=dev)
        self._qsa_qf16 = torch.zeros((TMAX, 16, 256), dtype=torch.float16, device=dev)
        self._qsa_gated = torch.zeros((TMAX, 4096), dtype=torch.float32, device=dev)

        # MoE scratch (stride 8 per unique expert to support T <= 8 for DFlash2!)
        self._router_logits = torch.zeros((TMAX, 256), dtype=torch.float32, device=dev)
        self._u_exp = torch.zeros((TMAX * 8,), dtype=torch.int32, device=dev)
        self._u_cnt = torch.zeros((TMAX * 8,), dtype=torch.int32, device=dev)
        self._u_toks = torch.zeros((TMAX * 8 * 8,), dtype=torch.int32, device=dev)
        self._u_slots = torch.zeros((TMAX * 8 * 8,), dtype=torch.int32, device=dev)
        self._u_w = torch.zeros((TMAX * 8 * 8,), dtype=torch.float32, device=dev)
        self._d_nu = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._moe_mid = torch.zeros((TMAX * 9, 512), dtype=torch.float32, device=dev)
        self._moe_routes = torch.zeros((TMAX * 8, 2048), dtype=torch.float32, device=dev)
        self._sh_mid = torch.zeros((TMAX, 512), dtype=torch.float32, device=dev)
        self._sh_down = torch.zeros((TMAX, 2048), dtype=torch.float32, device=dev)

        # Logits & argmax
        self._logits = torch.zeros((TMAX, self.vocab_size), dtype=torch.float32, device=dev)
        self._p_val = torch.zeros((TMAX, 256), dtype=torch.float32, device=dev)
        self._p_idx = torch.zeros((TMAX, 256), dtype=torch.int32, device=dev)
        self._out_tok = torch.zeros((TMAX,), dtype=torch.int32, device=dev)
        self._out_max = torch.zeros((TMAX,), dtype=torch.float32, device=dev)

        # MTP draft persistent I/O & scratch (inputs packed in _d_meta[15:17], outputs packed in _mtp_out_packed[2]!)
        self._mtp_tok_in = self._d_meta[15:16]
        self._mtp_pos_in = self._d_meta[16:17]
        self._mtp_h_in = torch.zeros((1, 8192), dtype=torch.float32, device=dev)
        self._mtp_h_out = torch.zeros((1, 8192), dtype=torch.float32, device=dev)
        self._mtp_emb = torch.zeros((1, 2048), dtype=torch.float32, device=dev)
        self._mtp_5x = torch.zeros((5, 2048), dtype=torch.float32, device=dev)
        self._mtp_qi_5 = torch.zeros((5, 64, 8), dtype=torch.int32, device=dev)
        self._mtp_sc_5 = torch.zeros((5, 64), dtype=torch.float32, device=dev)
        self._mtp_sm_5 = torch.zeros((5, 64), dtype=torch.float32, device=dev)
        self._mtp_e_proj = torch.zeros((1, 2048), dtype=torch.float32, device=dev)
        self._mtp_out_packed = torch.zeros((2,), dtype=torch.int32, device=dev)
        self._h_mtp_out_pin = torch.zeros((2,), dtype=torch.int32, device="cpu", pin_memory=True)
        self._mtp_tok_out = self._mtp_out_packed[0:1]
        self._mtp_max_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._mtp_prob_psum = torch.zeros((256,), dtype=torch.float32, device=dev)
        self._mtp_prob_out = self._mtp_out_packed[1:2].view(torch.float32)

        # DFlash2 block-diffusion drafter persistent I/O & scratch (for HIP Graphs c=1..8!)
        self._dfl_taps = torch.zeros((TMAX, 5 * 2048), dtype=torch.float16, device=dev)
        self._dfl_ctx_pos0 = self._d_meta[12:13]
        self._dfl_anchor_pos = self._d_meta[13:14]
        self._dfl_anchor_id = self._d_meta[14:15]
        self._dfl_qi_10k = torch.zeros((TMAX, 320, 8), dtype=torch.int32, device=dev)
        self._dfl_sc_10k = torch.zeros((TMAX, 320), dtype=torch.float32, device=dev)
        self._dfl_sm_10k = torch.zeros((TMAX, 320), dtype=torch.float32, device=dev)
        self._dfl_ctx_f32 = torch.zeros((TMAX, 2048), dtype=torch.float32, device=dev)
        self._dfl_ctx_qi = torch.zeros((TMAX, 64, 8), dtype=torch.int32, device=dev)
        self._dfl_ctx_sc = torch.zeros((TMAX, 64), dtype=torch.float32, device=dev)
        self._dfl_ctx_sm = torch.zeros((TMAX, 64), dtype=torch.float32, device=dev)
        self._dfl_ctx_kv = torch.zeros((TMAX, 512), dtype=torch.float32, device=dev)
        self._dfl_x = torch.zeros((8, 2048), dtype=torch.float32, device=dev)
        self._dfl_h = torch.zeros((8, 2048), dtype=torch.float32, device=dev)
        self._dfl_dyn = torch.zeros((8, 512), dtype=torch.float32, device=dev)
        self._dfl_qkv = torch.zeros((8, 2560), dtype=torch.float32, device=dev)
        self._dfl_qb = torch.zeros((8, 16, 128), dtype=torch.float16, device=dev)
        self._dfl_kb = torch.zeros((8, 2, 128), dtype=torch.float16, device=dev)
        self._dfl_vb = torch.zeros((8, 2, 128), dtype=torch.float16, device=dev)
        self._dfl_o = torch.zeros((8, 2048), dtype=torch.float32, device=dev)
        self._dfl_gu = torch.zeros((8, 12288), dtype=torch.float32, device=dev)
        self._dfl_qi_6k = torch.zeros((8, 192, 8), dtype=torch.int32, device=dev)
        self._dfl_sc_6k = torch.zeros((8, 192), dtype=torch.float32, device=dev)
        self._dfl_sm_6k = torch.zeros((8, 192), dtype=torch.float32, device=dev)
        self._dfl_mlp = torch.zeros((8, 2048), dtype=torch.float32, device=dev)
        self._dfl_logits = torch.zeros((7, 65536), dtype=torch.float32, device=dev)
        self._dfl_v1 = torch.zeros((7, 256, 16), dtype=torch.float32, device=dev)
        self._dfl_i1 = torch.zeros((7, 256, 16), dtype=torch.int32, device=dev)
        self._dfl_unary = torch.zeros((7, 16), dtype=torch.float32, device=dev)
        self._dfl_cand = torch.zeros((7, 16), dtype=torch.int32, device=dev)
        self._dfl_hp = torch.zeros((7, 256), dtype=torch.float32, device=dev)
        self._dfl_out_packed = torch.zeros((14,), dtype=torch.int32, device=dev)
        self._h_dfl_out_pin = torch.zeros((14,), dtype=torch.int32, device="cpu", pin_memory=True)
        self._dfl_draft_ids = self._dfl_out_packed[0:7]
        self._dfl_conf = self._dfl_out_packed[7:14].view(torch.float32)
        self._h_dfl_ids_pin = self._h_dfl_out_pin[0:7]
        self._h_dfl_conf_pin = self._h_dfl_out_pin[7:14].view(torch.float32)
        # Reusable GQA-8 Split-KV scratch buffers (shared by Target QSA & DFlash2 for long_ctx > 384!)
        self._splitkv_po = torch.zeros((TMAX, 16, 32, 256), dtype=torch.float32, device=dev)
        self._splitkv_ml = torch.zeros((TMAX, 16, 32, 2), dtype=torch.float32, device=dev)

    # -----------------------------------------------------------------------
    # Low-level HIP dispatch helpers (Decode & Verify T=1..4)
    # -----------------------------------------------------------------------
    def _run_hc_decode(
        self,
        streams: torch.Tensor,
        delta: torch.Tensor | None,
        hc: _HCWeights,
        has_inj: bool,
        T: int,
        stream_ptr: int,
    ) -> None:
        """Full-MLP HC decode (512-CTA hc_up_collapse for peak cold-DRAM hiding) + quantized _qi_2k!"""
        lib = self.lib
        lib.launch_i4_hc_inject_norm_q8(
            streams.data_ptr(),
            delta.data_ptr() if delta is not None else 0,
            self._inj.data_ptr() if delta is not None else 0,
            hc.hc_norm.data_ptr(),
            self._norm.data_ptr(),
            self._qi_8k.data_ptr(),
            self._sc_8k.data_ptr(),
            self._sm_8k.data_ptr(),
            T,
            stream_ptr,
        )
        lib.launch_i4_hc_down_gate(
            self._qi_8k.data_ptr(), self._sc_8k.data_ptr(), self._sm_8k.data_ptr(),
            hc.down_q4.data_ptr(), hc.down_sc.data_ptr(),
            self._down_act.data_ptr(), self._inj.data_ptr() if has_inj else 0,
            T, 260 if has_inj else 256, stream_ptr,
        )
        lib.launch_i4_hc_up_collapse_q8(
            self._down_act.data_ptr(), hc.up_q4.data_ptr(), hc.up_sc.data_ptr(),
            self._norm.data_ptr(), self._mixed.data_ptr(),
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            T, stream_ptr,
        )

    def _run_moe_decode(self, lw: _LayerWeights, T: int, stream_ptr: int) -> None:
        """Merged MoE + Shared decode (eliminates 120 launches/token & hides 71 MB Shared inside MoE tail!)."""
        lib = self.lib
        max_u = T * 8
        lib.launch_i4_router_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            lw.router_q4.data_ptr(), lw.router_sc.data_ptr(),
            self._router_logits.data_ptr(), T, stream_ptr,
        )
        lib.launch_i4_moe_route_dedup(
            self._router_logits.data_ptr(),
            self._u_exp.data_ptr(), self._u_cnt.data_ptr(), self._u_toks.data_ptr(),
            self._u_slots.data_ptr(), self._u_w.data_ptr(), self._d_nu.data_ptr(),
            T, stream_ptr,
        )
        lib.launch_i4_moe_gate_up_silu_with_shared(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            lw.exp_gu_q4.data_ptr(), lw.exp_gu_sc.data_ptr(),
            lw.sh_gu_q4.data_ptr(), lw.sh_gu_sc.data_ptr(),
            self._moe_mid.data_ptr(),
            self._u_exp.data_ptr(), self._u_cnt.data_ptr(), self._u_toks.data_ptr(),
            self._u_slots.data_ptr(), self._d_nu.data_ptr(), max_u, T, stream_ptr,
        )
        lib.launch_i4_quant_q8_1(
            self._moe_mid.data_ptr(), self._qi_moe.data_ptr(), self._sc_moe.data_ptr(), self._sm_moe.data_ptr(),
            T * 9, 512, stream_ptr,
        )
        lib.launch_i4_moe_down_with_shared(
            self._qi_moe.data_ptr(), self._sc_moe.data_ptr(), self._sm_moe.data_ptr(),
            lw.exp_dn_q4.data_ptr(), lw.exp_dn_sc.data_ptr(),
            lw.sh_dn_q4.data_ptr(), lw.sh_dn_sc.data_ptr(),
            self._moe_routes.data_ptr(), self._sh_down.data_ptr(),
            self._u_exp.data_ptr(), self._u_cnt.data_ptr(), self._u_slots.data_ptr(),
            self._u_w.data_ptr(), self._d_nu.data_ptr(), max_u, T, stream_ptr,
        )
        lib.launch_i4_moe_sum8_shared(
            self._moe_routes.data_ptr(), self._sh_down.data_ptr(), self._mixed.data_ptr(),
            lw.sh_gate_f32.data_ptr(), self._delta.data_ptr(), T, stream_ptr,
        )

    def _record_target_forward(self, state: _EngineState, T: int, commit_now: int, stream_ptr: int, *, long_ctx: bool = False) -> None:
        """Record full 40-layer target forward + lm_head + argmax onto stream_ptr (HIP-Graph safe!)."""
        lib = self.lib
        d_prev_ptr = 0 if commit_now else self._d_prev_n.data_ptr()

        # Token embedding -> replicated [T, 4, 2048]
        lib.launch_i4_fp16_embed(
            self._d_tok_ids.data_ptr(), self.embed_w.data_ptr(), self._streams.data_ptr(), T, 1, stream_ptr
        )

        for i, lw in enumerate(self.layers):
            if i == 1:
                # Inject layer 0 MLP delta before PLE!
                lib.launch_i4_hyper_inject_only(
                    self._streams.data_ptr(), self._delta.data_ptr(), self._inj.data_ptr(), T, stream_ptr
                )
                # Layer 1 PLE / Engram block
                if self.engram.on_gpu:
                    lib.launch_i4_gpu_engram_gather_dequant(
                        self.engram.table_gpu.data_ptr(), self.engram.lut_gpu.data_ptr(),
                        self._d_tok_ids.data_ptr(), self._d_engram_ctx.data_ptr(),
                        int(self.engram.eos),
                        int(self.engram.multipliers[0]), int(self.engram.multipliers[1]), int(self.engram.multipliers[2]),
                        self.engram.sizes_gpu.data_ptr(), self.engram.offsets_gpu.data_ptr(),
                        0, self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                        T, stream_ptr,
                    )
                else:
                    lib.launch_i4_fp8_engram_dequant(
                        self._d_engram_u8.data_ptr(), self.engram.lut_gpu.data_ptr(), self._engram_f32.data_ptr(), T, stream_ptr
                    )
                    lib.launch_i4_quant_q8_1(
                        self._engram_f32.data_ptr(), self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                        T, 2048, stream_ptr,
                    )
                lib.launch_i4_gemv(
                    self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                    self.ple.key_q4.data_ptr(), self.ple.key_sc.data_ptr(), self._ple_key.data_ptr(),
                    T, 8192, 2048, stream_ptr,
                )
                lib.launch_i4_gemv(
                    self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                    self.ple.val_q4.data_ptr(), self.ple.val_sc.data_ptr(), self._ple_val.data_ptr(),
                    T, 2048, 2048, stream_ptr,
                )
                lib.launch_i4_engram_gate_norm(
                    self._ple_key.data_ptr(), self._streams.data_ptr(), self._ple_val.data_ptr(),
                    self.ple.key_norm.data_ptr(), self.ple.query_norm.data_ptr(), self.ple.conv_norm.data_ptr(),
                    self._ple_raw.data_ptr(), self._ple_normed.data_ptr(), T, stream_ptr,
                )
                lib.launch_i4_ple_conv_commit_verify(
                    self._streams.data_ptr(), self._ple_raw.data_ptr(), self._ple_normed.data_ptr(),
                    state.ple_hist.data_ptr(), state.ple_hist_prev.data_ptr() if not commit_now else 0,
                    d_prev_ptr, self.ple.conv_w.data_ptr(), T, commit_now, stream_ptr,
                )
                prev_delta = None
            else:
                prev_delta = None if i == 0 else self._delta

            # Attention HC (also populates _qi_2k/_sc_2k/_sm_2k AND injects layer i-1's MLP delta into _streams!)
            self._run_hc_decode(self._streams, prev_delta, lw.attn_hc, True, T, stream_ptr)
            # Capture DFlash2 tap right after layer L+1 injects layer L's MLP delta (5x 1 us, zero atomics!)
            if self.dflash is not None and not commit_now and i in self._dfl_tap_after_layer:
                lib.launch_i4_streams_mean4_tap(
                    self._streams.data_ptr(), self._dfl_taps.data_ptr(),
                    T, self._dfl_tap_after_layer[i], len(self.dflash.target_layer_ids), stream_ptr,
                )

            if lw.is_qsa:
                qi = self._qsa_layer_map[i]
                lib.launch_i4_gemv(
                    self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                    lw.qkvg_q4.data_ptr(), lw.qkvg_sc.data_ptr(), self._qsa_qkvg.data_ptr(),
                    T, 9216, 2048, stream_ptr,
                )
                lib.launch_i4_qsa_norm_rope_write_kv(
                    self._qsa_qkvg.data_ptr(), lw.q_norm.data_ptr(), lw.k_norm.data_ptr(),
                    self.cos_cache.data_ptr(), self.sin_cache.data_ptr(),
                    self._qsa_qf16.data_ptr(), state.k_caches[qi].data_ptr(), state.v_caches[qi].data_ptr(),
                    self._d_pos0.data_ptr(), T, 9216, stream_ptr,
                )
                if long_ctx:
                    lib.launch_i4_qsa_attn_gate_q8_splitkv(
                        self._qsa_qf16.data_ptr(), state.k_caches[qi].data_ptr(), state.v_caches[qi].data_ptr(),
                        self._qsa_qkvg.data_ptr(),
                        self._splitkv_po.data_ptr(), self._splitkv_ml.data_ptr(),
                        self._qi_4k.data_ptr(), self._sc_4k.data_ptr(), self._sm_4k.data_ptr(),
                        self._d_pos0.data_ptr(), T, 9216, 5120, stream_ptr,
                    )
                else:
                    lib.launch_i4_qsa_attn_gate_q8(
                        self._qsa_qf16.data_ptr(), state.k_caches[qi].data_ptr(), state.v_caches[qi].data_ptr(),
                        self._qsa_qkvg.data_ptr(),
                        self._qi_4k.data_ptr(), self._sc_4k.data_ptr(), self._sm_4k.data_ptr(),
                        self._d_pos0.data_ptr(), T, 9216, 5120, stream_ptr,
                    )
                lib.launch_i4_gemv(
                    self._qi_4k.data_ptr(), self._sc_4k.data_ptr(), self._sm_4k.data_ptr(),
                    lw.o_q4.data_ptr(), lw.o_sc.data_ptr(), self._delta.data_ptr(),
                    T, 2048, 4096, stream_ptr,
                )
            else:
                gi = self._gdn_layer_map[i]
                lib.launch_i4_gemv(
                    self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                    lw.qkvz_q4.data_ptr(), lw.qkvz_sc.data_ptr(), self._qkvz.data_ptr(),
                    T, 12288, 2048, stream_ptr,
                )
                lib.launch_i4_gdn_ab_beta_g(
                    self._mixed.data_ptr(), lw.ab_f16_t.data_ptr(), lw.A_log.data_ptr(), lw.dt_bias.data_ptr(),
                    self._gdn_beta.data_ptr(), self._gdn_g.data_ptr(), T, stream_ptr,
                )
                lib.launch_i4_gdn_conv_qk(
                    self._qkvz.data_ptr(), state.conv_states[gi].data_ptr(),
                    state.conv_hist[gi].data_ptr() if not commit_now else 0,
                    d_prev_ptr, lw.conv_w.data_ptr(), 0,
                    self._gdn_q.data_ptr(), self._gdn_k.data_ptr(), self._gdn_v.data_ptr(),
                    T, commit_now, stream_ptr,
                )
                lib.launch_i4_gdn_commit_verify(
                    state.rec_states[gi].data_ptr(),
                    state.k_prev[gi].data_ptr() if not commit_now else 0,
                    state.v_prev[gi].data_ptr() if not commit_now else 0,
                    state.beta_prev[gi].data_ptr() if not commit_now else 0,
                    state.g_prev[gi].data_ptr() if not commit_now else 0,
                    d_prev_ptr,
                    self._gdn_q.data_ptr(), self._gdn_k.data_ptr(), self._gdn_v.data_ptr(),
                    self._gdn_beta.data_ptr(), self._gdn_g.data_ptr(),
                    self._gdn_core.data_ptr(), T, commit_now, stream_ptr,
                )
                if not commit_now:
                    # Single-launch GPU copy of (k, v, beta, g) for deferred commit (replaces 4 PyTorch copies!)
                    lib.launch_i4_gdn_save_prev(
                        self._gdn_k.data_ptr(), self._gdn_v.data_ptr(),
                        self._gdn_beta.data_ptr(), self._gdn_g.data_ptr(),
                        state.k_prev[gi].data_ptr(), state.v_prev[gi].data_ptr(),
                        state.beta_prev[gi].data_ptr(), state.g_prev[gi].data_ptr(),
                        T, stream_ptr,
                    )
                lib.launch_i4_gdn_out_norm_gate_q8(
                    self._gdn_core.data_ptr(), self._qkvz.data_ptr(), lw.gdn_norm.data_ptr(),
                    self._qi_4k.data_ptr(), self._sc_4k.data_ptr(), self._sm_4k.data_ptr(),
                    T, stream_ptr,
                )
                lib.launch_i4_gemv(
                    self._qi_4k.data_ptr(), self._sc_4k.data_ptr(), self._sm_4k.data_ptr(),
                    lw.out_q4.data_ptr(), lw.out_sc.data_ptr(), self._delta.data_ptr(),
                    T, 2048, 4096, stream_ptr,
                )

            # MLP HC + MoE + Shared
            self._run_hc_decode(self._streams, self._delta, lw.mlp_hc, True, T, stream_ptr)
            self._run_moe_decode(lw, T, stream_ptr)

        # Final HC (also populates _qi_2k/_sc_2k/_sm_2k!)
        self._run_hc_decode(self._streams, self._delta, self.final_hc, False, T, stream_ptr)
        lib.launch_i4_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            self.lm_head_q4.data_ptr(), self.lm_head_sc.data_ptr(), self._logits.data_ptr(),
            T, self.vocab_size, 2048, stream_ptr,
        )
        lib.launch_i4_argmax(
            self._logits.data_ptr(), self._p_val.data_ptr(), self._p_idx.data_ptr(), 0,
            self._out_tok.data_ptr(), self._out_max.data_ptr(), T, self.vocab_size, stream_ptr,
        )

    def _record_mtp_draft_step(self, state: _EngineState, stream_ptr: int) -> None:
        """Record 1-token MTP draft forward (v64k head + d2t remap + exact top1_prob) onto stream_ptr."""
        assert self.mtp is not None and state.mtp_k_cache is not None and state.mtp_v_cache is not None
        lib = self.lib
        mtp = self.mtp
        lw = mtp.layer

        # Embed input token [1, 2048]
        lib.launch_i4_fp16_embed(
            self._mtp_tok_in.data_ptr(), self.embed_w.data_ptr(), self._mtp_emb.data_ptr(), 1, 0, stream_ptr
        )
        # Pre-FC norms: row 0 = enorm(emb[2048]), rows 1..4 = hnorm(h_in[8192])
        lib.launch_i4_mtp_pre_fc_norm(
            self._mtp_emb.data_ptr(), self._mtp_h_in.data_ptr(),
            mtp.enorm_w.data_ptr(), mtp.hnorm_w.data_ptr(), self._mtp_5x.data_ptr(), stream_ptr,
        )
        # Quantize all 5 rows of [2048] at once
        lib.launch_i4_quant_q8_1(
            self._mtp_5x.data_ptr(), self._mtp_qi_5.data_ptr(), self._mtp_sc_5.data_ptr(), self._mtp_sm_5.data_ptr(),
            5, 2048, stream_ptr,
        )
        # fc_embedding on row 0 -> _mtp_e_proj [1, 2048]
        lib.launch_i4_gemv(
            self._mtp_qi_5.data_ptr(), self._mtp_sc_5.data_ptr(), self._mtp_sm_5.data_ptr(),
            mtp.fc_emb_q4.data_ptr(), mtp.fc_emb_sc.data_ptr(), self._mtp_e_proj.data_ptr(),
            1, 2048, 2048, stream_ptr,
        )
        # fc_hidden on rows 1..4 (T=4) -> _mtp_h_out [4, 2048]
        qi_h = self._mtp_qi_5[1:].data_ptr()
        sc_h = self._mtp_sc_5[1:].data_ptr()
        sm_h = self._mtp_sm_5[1:].data_ptr()
        lib.launch_i4_gemv(
            qi_h, sc_h, sm_h,
            mtp.fc_hid_q4.data_ptr(), mtp.fc_hid_sc.data_ptr(), self._mtp_h_out.data_ptr(),
            4, 2048, 2048, stream_ptr,
        )
        # Broadcast-add e_proj onto all 4 streams of _mtp_h_out
        lib.launch_i4_mtp_add_eh(self._mtp_e_proj.data_ptr(), self._mtp_h_out.data_ptr(), stream_ptr)

        # MTP Attention HC + QSA (merged qkvg!)
        self._run_hc_decode(self._mtp_h_out, None, lw.attn_hc, True, 1, stream_ptr)
        lib.launch_i4_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            lw.qkvg_q4.data_ptr(), lw.qkvg_sc.data_ptr(), self._qsa_qkvg.data_ptr(),
            1, 9216, 2048, stream_ptr,
        )
        lib.launch_i4_qsa_norm_rope_write_kv(
            self._qsa_qkvg.data_ptr(), lw.q_norm.data_ptr(), lw.k_norm.data_ptr(),
            mtp.cos_cache.data_ptr(), mtp.sin_cache.data_ptr(),
            self._qsa_qf16.data_ptr(), state.mtp_k_cache.data_ptr(), state.mtp_v_cache.data_ptr(),
            self._mtp_pos_in.data_ptr(), 1, 9216, stream_ptr,
        )
        lib.launch_i4_qsa_attn_gate_q8(
            self._qsa_qf16.data_ptr(), state.mtp_k_cache.data_ptr(), state.mtp_v_cache.data_ptr(),
            self._qsa_qkvg.data_ptr(),
            self._qi_4k.data_ptr(), self._sc_4k.data_ptr(), self._sm_4k.data_ptr(),
            self._mtp_pos_in.data_ptr(), 1, 9216, 5120, stream_ptr,
        )
        lib.launch_i4_gemv(
            self._qi_4k.data_ptr(), self._sc_4k.data_ptr(), self._sm_4k.data_ptr(),
            lw.o_q4.data_ptr(), lw.o_sc.data_ptr(), self._delta.data_ptr(),
            1, 2048, 4096, stream_ptr,
        )

        # MTP MLP HC + MoE + Shared
        self._run_hc_decode(self._mtp_h_out, self._delta, lw.mlp_hc, True, 1, stream_ptr)
        self._run_moe_decode(lw, 1, stream_ptr)

        # MTP Mixer HC (injects MLP delta into _mtp_h_out -> next step's hidden_hc, AND populates _qi_2k!)
        self._run_hc_decode(self._mtp_h_out, self._delta, mtp.mixer_hc, False, 1, stream_ptr)

        # v64k LM head (only 72 MB!) + argmax(+d2t) + exact top1 softmax probability
        lib.launch_i4_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            mtp.lm_head_q4.data_ptr(), mtp.lm_head_sc.data_ptr(), self._logits.data_ptr(),
            1, mtp.vocab_size, 2048, stream_ptr,
        )
        lib.launch_i4_argmax(
            self._logits.data_ptr(), self._p_val.data_ptr(), self._p_idx.data_ptr(),
            mtp.d2t.data_ptr() if mtp.d2t is not None else 0,
            self._mtp_tok_out.data_ptr(), self._mtp_max_out.data_ptr(), 1, mtp.vocab_size, stream_ptr,
        )
        lib.launch_i4_top1_prob(
            self._logits.data_ptr(), self._mtp_max_out.data_ptr(),
            self._mtp_prob_psum.data_ptr(), self._mtp_prob_out.data_ptr(),
            mtp.vocab_size, stream_ptr,
        )

    def _record_mtp_kv_only_step(self, state: _EngineState, stream_ptr: int) -> None:
        """Ultra-fast ~0.08 ms MTP KV-cache catch-up step (skips QSA attn, o_proj, MoE, mixer HC, and 72 MB lm_head!)."""
        assert self.mtp is not None and state.mtp_k_cache is not None and state.mtp_v_cache is not None
        lib = self.lib
        mtp = self.mtp
        lw = mtp.layer

        lib.launch_i4_fp16_embed(
            self._mtp_tok_in.data_ptr(), self.embed_w.data_ptr(), self._mtp_emb.data_ptr(), 1, 0, stream_ptr
        )
        lib.launch_i4_mtp_pre_fc_norm(
            self._mtp_emb.data_ptr(), self._mtp_h_in.data_ptr(),
            mtp.enorm_w.data_ptr(), mtp.hnorm_w.data_ptr(), self._mtp_5x.data_ptr(), stream_ptr,
        )
        lib.launch_i4_quant_q8_1(
            self._mtp_5x.data_ptr(), self._mtp_qi_5.data_ptr(), self._mtp_sc_5.data_ptr(), self._mtp_sm_5.data_ptr(),
            5, 2048, stream_ptr,
        )
        lib.launch_i4_gemv(
            self._mtp_qi_5.data_ptr(), self._mtp_sc_5.data_ptr(), self._mtp_sm_5.data_ptr(),
            mtp.fc_emb_q4.data_ptr(), mtp.fc_emb_sc.data_ptr(), self._mtp_e_proj.data_ptr(),
            1, 2048, 2048, stream_ptr,
        )
        lib.launch_i4_gemv(
            self._mtp_qi_5[1:].data_ptr(), self._mtp_sc_5[1:].data_ptr(), self._mtp_sm_5[1:].data_ptr(),
            mtp.fc_hid_q4.data_ptr(), mtp.fc_hid_sc.data_ptr(), self._mtp_h_out.data_ptr(),
            4, 2048, 2048, stream_ptr,
        )
        lib.launch_i4_mtp_add_eh(self._mtp_e_proj.data_ptr(), self._mtp_h_out.data_ptr(), stream_ptr)
        self._run_hc_decode(self._mtp_h_out, None, lw.attn_hc, True, 1, stream_ptr)
        lib.launch_i4_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            lw.qkv_q4.data_ptr(), lw.qkv_sc.data_ptr(), self._qsa_qkvg.data_ptr(),
            1, 5120, 2048, stream_ptr,
        )
        lib.launch_i4_qsa_norm_rope_write_kv(
            self._qsa_qkvg.data_ptr(), lw.q_norm.data_ptr(), lw.k_norm.data_ptr(),
            mtp.cos_cache.data_ptr(), mtp.sin_cache.data_ptr(),
            self._qsa_qf16.data_ptr(), state.mtp_k_cache.data_ptr(), state.mtp_v_cache.data_ptr(),
            self._mtp_pos_in.data_ptr(), 1, 5120, stream_ptr,
        )

    def _record_dflash_ctx_append(
        self, state: _EngineState, taps_ptr: int, c: int, stream_ptr: int
    ) -> None:
        """Append c context tap rows [c, 10240] fp16 into all 5 DFlash2 KV caches at _dfl_ctx_pos0..+c-1."""
        assert self.dflash is not None
        lib = self.lib
        dfl = self.dflash
        lib.launch_i4_quant_f16_q8_1(
            taps_ptr, self._dfl_qi_10k.data_ptr(), self._dfl_sc_10k.data_ptr(), self._dfl_sm_10k.data_ptr(),
            c, 10240, stream_ptr,
        )
        lib.launch_i4_gemv(
            self._dfl_qi_10k.data_ptr(), self._dfl_sc_10k.data_ptr(), self._dfl_sm_10k.data_ptr(),
            dfl.fc_q4.data_ptr(), dfl.fc_sc.data_ptr(), self._dfl_ctx_f32.data_ptr(),
            c, 2048, 10240, stream_ptr,
        )
        lib.launch_i4_dfl_rmsnorm_q8(
            self._dfl_ctx_f32.data_ptr(), dfl.hidden_norm.data_ptr(), 0,
            self._dfl_ctx_qi.data_ptr(), self._dfl_ctx_sc.data_ptr(), self._dfl_ctx_sm.data_ptr(),
            0, c, stream_ptr,
        )
        for l, dlw in enumerate(dfl.layers):
            lib.launch_i4_gemv(
                self._dfl_ctx_qi.data_ptr(), self._dfl_ctx_sc.data_ptr(), self._dfl_ctx_sm.data_ptr(),
                dlw.kv_q4.data_ptr(), dlw.kv_sc.data_ptr(), self._dfl_ctx_kv.data_ptr(),
                c, 512, 2048, stream_ptr,
            )
            lib.launch_i4_dfl_ctx_kv_norm_rope(
                self._dfl_ctx_kv.data_ptr(), dlw.k_norm.data_ptr(),
                dfl.cos_cache.data_ptr(), dfl.sin_cache.data_ptr(),
                state.dfl_k_caches[l].data_ptr(), state.dfl_v_caches[l].data_ptr(),
                self._dfl_ctx_pos0.data_ptr(), c, stream_ptr,
            )

    def _record_dflash_block_body(self, state: _EngineState, stream_ptr: int, *, long_ctx: bool = False) -> None:
        """Run the 5-layer DFlash2 block forward (B=8) + v64k lm_head + top-16 + CandidateSelector walk."""
        assert self.dflash is not None
        lib = self.lib
        dfl = self.dflash

        # Build block_embeds[8, 2048] = [emb(anchor), emb(mask)*7] on GPU
        lib.launch_i4_dfl_build_block_embed(
            self._dfl_anchor_id.data_ptr(), self.embed_w.data_ptr(), self._dfl_x.data_ptr(),
            dfl.mask_token_id, stream_ptr,
        )

        for l, dlw in enumerate(dfl.layers):
            # Attention sub-block
            lib.launch_i4_dfl_rmsnorm_q8(
                self._dfl_x.data_ptr(), dlw.in_norm.data_ptr(), self._dfl_h.data_ptr(),
                self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                0, 8, stream_ptr,
            )
            lib.launch_i4_gemv(
                self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                dlw.attn_conv_q4.data_ptr(), dlw.attn_conv_sc.data_ptr(), self._dfl_dyn.data_ptr(),
                8, 512, 2048, stream_ptr,
            )
            lib.launch_i4_dfl_dyn_conv(
                self._dfl_h.data_ptr(), self._dfl_dyn.data_ptr(),
                dlw.attn_pre_b0.data_ptr(), dlw.attn_pre_b1.data_ptr(),
                0, self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                0, stream_ptr,
            )
            lib.launch_i4_gemv(
                self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                dlw.qkv_q4.data_ptr(), dlw.qkv_sc.data_ptr(), self._dfl_qkv.data_ptr(),
                8, 2560, 2048, stream_ptr,
            )
            lib.launch_i4_dfl_blk_qkv_norm_rope(
                self._dfl_qkv.data_ptr(), dlw.q_norm.data_ptr(), dlw.k_norm_blk.data_ptr(),
                dfl.cos_cache.data_ptr(), dfl.sin_cache.data_ptr(),
                self._dfl_qb.data_ptr(), self._dfl_kb.data_ptr(), self._dfl_vb.data_ptr(),
                self._dfl_anchor_pos.data_ptr(), stream_ptr,
            )
            if long_ctx:
                lib.launch_i4_dfl_attn_q8_splitkv(
                    self._dfl_qb.data_ptr(),
                    state.dfl_k_caches[l].data_ptr(), state.dfl_v_caches[l].data_ptr(),
                    self._dfl_kb.data_ptr(), self._dfl_vb.data_ptr(),
                    self._splitkv_po.data_ptr(), self._splitkv_ml.data_ptr(),
                    self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                    self._dfl_anchor_pos.data_ptr(), stream_ptr,
                )
            else:
                lib.launch_i4_dfl_attn_q8(
                    self._dfl_qb.data_ptr(),
                    state.dfl_k_caches[l].data_ptr(), state.dfl_v_caches[l].data_ptr(),
                    self._dfl_kb.data_ptr(), self._dfl_vb.data_ptr(),
                    self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                    self._dfl_anchor_pos.data_ptr(), stream_ptr,
                )
            lib.launch_i4_gemv(
                self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                dlw.o_q4.data_ptr(), dlw.o_sc.data_ptr(), self._dfl_o.data_ptr(),
                8, 2048, 2048, stream_ptr,
            )
            lib.launch_i4_dfl_dyn_conv(
                self._dfl_o.data_ptr(), self._dfl_dyn.data_ptr(),
                dlw.attn_fin_b0.data_ptr(), dlw.attn_fin_b1.data_ptr(),
                self._dfl_x.data_ptr(), 0, 0, 0, 1, stream_ptr,
            )

            # MLP sub-block
            lib.launch_i4_dfl_rmsnorm_q8(
                self._dfl_x.data_ptr(), dlw.post_norm.data_ptr(), self._dfl_h.data_ptr(),
                self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                0, 8, stream_ptr,
            )
            lib.launch_i4_gemv(
                self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                dlw.mlp_conv_q4.data_ptr(), dlw.mlp_conv_sc.data_ptr(), self._dfl_dyn.data_ptr(),
                8, 512, 2048, stream_ptr,
            )
            lib.launch_i4_dfl_dyn_conv(
                self._dfl_h.data_ptr(), self._dfl_dyn.data_ptr(),
                dlw.mlp_pre_b0.data_ptr(), dlw.mlp_pre_b1.data_ptr(),
                0, self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                0, stream_ptr,
            )
            lib.launch_i4_gemv(
                self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
                dlw.mlp_gu_q4.data_ptr(), dlw.mlp_gu_sc.data_ptr(), self._dfl_gu.data_ptr(),
                8, 12288, 2048, stream_ptr,
            )
            lib.launch_i4_dfl_silu_mul_q8(
                self._dfl_gu.data_ptr(),
                self._dfl_qi_6k.data_ptr(), self._dfl_sc_6k.data_ptr(), self._dfl_sm_6k.data_ptr(),
                stream_ptr,
            )
            lib.launch_i4_gemv(
                self._dfl_qi_6k.data_ptr(), self._dfl_sc_6k.data_ptr(), self._dfl_sm_6k.data_ptr(),
                dlw.mlp_dn_q4.data_ptr(), dlw.mlp_dn_sc.data_ptr(), self._dfl_mlp.data_ptr(),
                8, 2048, 6144, stream_ptr,
            )
            lib.launch_i4_dfl_dyn_conv(
                self._dfl_mlp.data_ptr(), self._dfl_dyn.data_ptr(),
                dlw.mlp_fin_b0.data_ptr(), dlw.mlp_fin_b1.data_ptr(),
                self._dfl_x.data_ptr(), 0, 0, 0, 1, stream_ptr,
            )

        # Final RMSNorm on rows 1..7 (S=7 draft slots!) -> lm_head_v64k + selector.hidden_projection + Top-16 + walk!
        lib.launch_i4_dfl_rmsnorm_q8(
            self._dfl_x.data_ptr(), dfl.norm_w.data_ptr(), 0,
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            1, 7, stream_ptr,
        )
        lib.launch_i4_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            dfl.lm_head_q4.data_ptr(), dfl.lm_head_sc.data_ptr(), self._dfl_logits.data_ptr(),
            7, dfl.vocab_size, 2048, stream_ptr,
        )
        lib.launch_i4_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            dfl.sel_hp_q4.data_ptr(), dfl.sel_hp_sc.data_ptr(), self._dfl_hp.data_ptr(),
            7, 256, 2048, stream_ptr,
        )
        lib.launch_i4_dfl_topk16(
            self._dfl_logits.data_ptr(), self._dfl_v1.data_ptr(), self._dfl_i1.data_ptr(),
            dfl.d2t.data_ptr() if dfl.d2t is not None else 0,
            self._dfl_unary.data_ptr(), self._dfl_cand.data_ptr(), dfl.vocab_size, stream_ptr,
        )
        lib.launch_i4_dfl_selector_walk(
            self._dfl_unary.data_ptr(), self._dfl_cand.data_ptr(), self._dfl_hp.data_ptr(),
            dfl.pred_cb.data_ptr(), dfl.succ_cb.data_ptr(), self._dfl_anchor_id.data_ptr(),
            self._dfl_draft_ids.data_ptr(), self._dfl_conf.data_ptr(), stream_ptr,
        )

    def _record_dflash_step(self, state: _EngineState, c: int, stream_ptr: int, *, long_ctx: bool = False) -> None:
        self._record_dflash_ctx_append(state, self._dfl_taps.data_ptr(), c, stream_ptr)
        self._record_dflash_block_body(state, stream_ptr, long_ctx=long_ctx)

    def _ensure_dflash_graph(self, state: _EngineState, c: int, *, long_ctx: bool = False) -> torch.cuda.CUDAGraph:
        cache = self._dflash_graphs_long if long_ctx else self._dflash_graphs
        cached = cache.get(c)
        if cached is not None and cached[1] is state:
            return cached[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._graph_stream):
            with torch.cuda.graph(g, stream=self._graph_stream):
                self._record_dflash_step(state, c, self._graph_stream.cuda_stream, long_ctx=long_ctx)
        self._graph_stream.synchronize()
        cache[c] = (g, state)
        return g

    def _dflash_prefill_and_first_draft(
        self, state: _EngineState, prompt_taps: torch.Tensor, anchor_tok: int, anchor_pos: int, *, long_ctx: bool = False
    ) -> tuple[list[int], list[float]]:
        """Append all prompt_taps [n, 10240] fp16 into DFlash2 KV caches (in slices of <=8) and draft first 7 tokens."""
        assert self.dflash is not None
        n = int(prompt_taps.shape[0])
        with torch.cuda.stream(self._graph_stream):
            sp = self._graph_stream.cuda_stream
            for start in range(0, n, 8):
                c = min(8, n - start)
                self._dfl_ctx_pos0[0].fill_(start)
                self._record_dflash_ctx_append(state, prompt_taps[start : start + c].contiguous().data_ptr(), c, sp)
            self._dfl_anchor_pos[0].fill_(anchor_pos)
            self._dfl_anchor_id[0].fill_(anchor_tok)
            self._record_dflash_block_body(state, sp, long_ctx=long_ctx)
            self._h_dfl_out_pin.copy_(self._dfl_out_packed, non_blocking=True)
            self._graph_stream.synchronize()
        return self._h_dfl_ids_pin.tolist(), self._h_dfl_conf_pin.tolist()

    def _ensure_t1_graph(self, state: _EngineState, *, long_ctx: bool = False) -> torch.cuda.CUDAGraph:
        cur = self._graph_t1_long if long_ctx else self._graph_t1
        if cur is not None and cur[1] is state:
            return cur[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._graph_stream):
            with torch.cuda.graph(g, stream=self._graph_stream):
                self._record_target_forward(state, 1, 1, self._graph_stream.cuda_stream, long_ctx=long_ctx)
        self._graph_stream.synchronize()
        if long_ctx:
            self._graph_t1_long = (g, state)
        else:
            self._graph_t1 = (g, state)
        return g

    def _ensure_verify_graph(self, state: _EngineState, T: int, *, long_ctx: bool = False) -> torch.cuda.CUDAGraph:
        cache = self._verify_graphs_long if long_ctx else self._verify_graphs
        cached = cache.get(T)
        if cached is not None and cached[1] is state:
            return cached[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._graph_stream):
            with torch.cuda.graph(g, stream=self._graph_stream):
                self._record_target_forward(state, T, 0, self._graph_stream.cuda_stream, long_ctx=long_ctx)
        self._graph_stream.synchronize()
        cache[T] = (g, state)
        return g

    def _ensure_draft_graph(self, state: _EngineState) -> torch.cuda.CUDAGraph:
        if self._draft_graph is not None and self._draft_graph[1] is state:
            return self._draft_graph[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._graph_stream):
            with torch.cuda.graph(g, stream=self._graph_stream):
                self._record_mtp_draft_step(state, self._graph_stream.cuda_stream)
        self._graph_stream.synchronize()
        self._draft_graph = (g, state)
        return g

    def _ensure_kv_only_graph(self, state: _EngineState) -> torch.cuda.CUDAGraph:
        if self._kv_only_graph is not None and self._kv_only_graph[1] is state:
            return self._kv_only_graph[0]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._graph_stream):
            with torch.cuda.graph(g, stream=self._graph_stream):
                self._record_mtp_kv_only_step(state, self._graph_stream.cuda_stream)
        self._graph_stream.synchronize()
        self._kv_only_graph = (g, state)
        return g

    # -----------------------------------------------------------------------
    # Chunked FP16 WMMA Prefill (Target + Batched MTP KV Prefill)
    # -----------------------------------------------------------------------
    def _wmma_linear(self, x_f16: torch.Tensor, w_q4: torch.Tensor, w_sc: torch.Tensor, out_f32: torch.Tensor, stream_ptr: int) -> None:
        M, K = int(x_f16.shape[0]), int(x_f16.shape[1])
        N = int(w_q4.shape[0])
        self.lib.launch_i4_wmma_dense_gemm(
            x_f16.data_ptr(), w_q4.data_ptr(), w_sc.data_ptr(), out_f32.data_ptr(), M, N, K, stream_ptr
        )

    def _wmma_linear_f16(self, x_f16: torch.Tensor, w_q4: torch.Tensor, w_sc: torch.Tensor, out_f16: torch.Tensor, stream_ptr: int) -> None:
        M, K = int(x_f16.shape[0]), int(x_f16.shape[1])
        N = int(w_q4.shape[0])
        self.lib.launch_i4_wmma_dense_gemm_f16(
            x_f16.data_ptr(), w_q4.data_ptr(), w_sc.data_ptr(), out_f16.data_ptr(), M, N, K, stream_ptr
        )

    def _get_prefill_bufs(self, T: int) -> dict[str, torch.Tensor]:
        bufs = self._prefill_bufs.get(T)
        if bufs is not None:
            return bufs
        dev = self.device
        nc = (T + 31) // 32
        max_tiles = (T * 8) // 32 + 256
        bufs = {
            "streams": torch.empty((T, 8192), dtype=torch.float32, device=dev),
            "norm_f16": torch.empty((T, 8192), dtype=torch.float16, device=dev),
            "down_all": torch.empty((T, 260), dtype=torch.float32, device=dev),
            "down_act_f16": torch.empty((T, 256), dtype=torch.float16, device=dev),
            "inj": torch.empty((T, 4), dtype=torch.float32, device=dev),
            "up_f32": torch.empty((1,), dtype=torch.float32, device=dev),
            "mixed_f16": torch.empty((T, 2048), dtype=torch.float16, device=dev),
            "delta": torch.empty((T, 2048), dtype=torch.float32, device=dev),
            "qkvz": torch.empty((T, 12288), dtype=torch.float16, device=dev),
            "gdn_q": torch.empty((T, 16, 128), dtype=torch.float32, device=dev),
            "gdn_k": torch.empty((T, 16, 128), dtype=torch.float32, device=dev),
            "gdn_v": torch.empty((T, 32, 128), dtype=torch.float32, device=dev),
            "gdn_beta": torch.empty((T, 32), dtype=torch.float32, device=dev),
            "gdn_g": torch.empty((T, 32), dtype=torch.float32, device=dev),
            "gdn_core": torch.empty((T, 32, 128), dtype=torch.float32, device=dev),
            "gdn_gated_f16": torch.empty((T, 4096), dtype=torch.float16, device=dev),
            "qsa_qkvg": torch.empty((T, 9216), dtype=torch.float16, device=dev),
            "qsa_qf16": torch.empty((T, 16, 256), dtype=torch.float16, device=dev),
            "qsa_gated_f16": torch.empty((T, 4096), dtype=torch.float16, device=dev),
            "router_logits": torch.empty((T, 256), dtype=torch.float32, device=dev),
            "sh_gu_out": torch.empty((T, 1024), dtype=torch.float32, device=dev),
            "sh_mid_f16": torch.empty((T, 512), dtype=torch.float16, device=dev),
            "sh_down_out": torch.empty((1,), dtype=torch.float32, device=dev) if T >= 1024 else torch.empty((T, 2048), dtype=torch.float32, device=dev),
            "sh_gate_vec": torch.empty((T,), dtype=torch.float32, device=dev),
            "moe_mid_f16": torch.empty((T * 8, 512), dtype=torch.float16, device=dev),
            "moe_down_f16": torch.empty((1,), dtype=torch.float16, device=dev) if T >= 1024 else torch.empty((T * 8, 2048), dtype=torch.float16, device=dev),
            "tile_exp": torch.empty((max_tiles,), dtype=torch.int32, device=dev),
            "tile_off": torch.empty((max_tiles,), dtype=torch.int32, device=dev),
            "tile_len": torch.empty((max_tiles,), dtype=torch.int32, device=dev),
            "d_ntiles": torch.empty((1,), dtype=torch.int32, device=dev),
            "moe_top_exp": torch.empty((T * 8,), dtype=torch.int32, device=dev),
            "moe_top_w": torch.empty((T * 8,), dtype=torch.float32, device=dev),
            "moe_counts": torch.zeros((256,), dtype=torch.int32, device=dev),
            "moe_offsets": torch.empty((256,), dtype=torch.int32, device=dev),
            "moe_cursor": torch.empty((256,), dtype=torch.int32, device=dev),
            "moe_sorted_tok": torch.empty((T * 8,), dtype=torch.int32, device=dev),
            "moe_sorted_w": torch.empty((T * 8,), dtype=torch.float32, device=dev),
            "idx_qk": torch.empty((T, 640), dtype=torch.float32, device=dev),
            "idx_q_f16": torch.empty((T, 4, 128), dtype=torch.float16, device=dev),
            "idx_q_blk": torch.empty(((T + 31) // 32, 4, 128), dtype=torch.float16, device=dev),
        }
        if T > 32:
            bufs["wy_W"] = torch.empty((32, nc, 32, 128), dtype=torch.bfloat16, device=dev)
            bufs["wy_U"] = torch.empty((32, nc, 32, 128), dtype=torch.bfloat16, device=dev)
            bufs["wy_Qd"] = torch.empty((32, nc, 32, 128), dtype=torch.bfloat16, device=dev)
            bufs["wy_Ks"] = torch.empty((32, nc, 32, 128), dtype=torch.bfloat16, device=dev)
            bufs["wy_QK"] = torch.empty((32, nc, 32, 32), dtype=torch.bfloat16, device=dev)
            bufs["wy_glexp"] = torch.empty((32, nc), dtype=torch.float32, device=dev)
        # Keep only the latest chunk size cached (plus 2048/4096) to bound VRAM!
        if len(self._prefill_bufs) >= 3:
            self._prefill_bufs.clear()
        self._prefill_bufs[T] = bufs
        return bufs

    def _prefill_hc(
        self,
        streams: torch.Tensor,
        delta: torch.Tensor | None,
        inj: torch.Tensor | None,
        hc: _HCWeights,
        has_inj: bool,
        norm_f16: torch.Tensor,
        down_all: torch.Tensor,
        down_act_f16: torch.Tensor,
        inj_out: torch.Tensor,
        up_f32: torch.Tensor,
        mixed_f16: torch.Tensor,
        stream_ptr: int,
    ) -> None:
        T = int(streams.shape[0])
        self.lib.launch_i4_prefill_hc_inject_norm_f16(
            streams.data_ptr(),
            delta.data_ptr() if delta is not None else 0,
            inj.data_ptr() if delta is not None else 0,
            hc.hc_norm.data_ptr(),
            norm_f16.data_ptr(),
            T,
            stream_ptr,
        )
        if T >= 128:
            # Dedicated BN=64 fused WMMA HC down + SiLU(0.25) / Sigmoid(0.25)*2 (eliminates 32% padding + dgate launch!)
            self.lib.launch_i4_wmma_hc_down_gate_f16(
                norm_f16.data_ptr(), hc.down_q4.data_ptr(), hc.down_sc.data_ptr(),
                down_act_f16.data_ptr(), inj_out.data_ptr() if has_inj else 0,
                T, 260 if has_inj else 256, stream_ptr,
            )
        elif has_inj:
            self._wmma_linear(norm_f16, hc.down_q4, hc.down_sc, down_all, stream_ptr)
            _i4_hc_down_gate_f16_kernel[(T,)](down_all, down_act_f16, inj_out, T, HAS_INJ=True, num_warps=4)
        else:
            down_256 = torch.empty((T, 256), dtype=torch.float32, device=self.device)
            self._wmma_linear(norm_f16, hc.down_q4, hc.down_sc, down_256, stream_ptr)
            _i4_hc_down_gate_f16_kernel[(T,)](down_256, down_act_f16, inj_out, T, HAS_INJ=False, num_warps=4)
        # Fused WMMA HC up + collapse (zero [T, 8192] DRAM write/read -> saves 10.7 GB @ pp2048!)
        self.lib.launch_i4_wmma_hc_up_collapse(
            down_act_f16.data_ptr(), hc.up_q4.data_ptr(), hc.up_sc.data_ptr(),
            norm_f16.data_ptr(), mixed_f16.data_ptr(), T, stream_ptr,
        )

    def _prefill_moe_wmma(
        self,
        mixed_f16: torch.Tensor,
        lw: _LayerWeights,
        delta_out: torch.Tensor,
        router_logits: torch.Tensor,
        sh_gu_out: torch.Tensor,
        sh_mid_f16: torch.Tensor,
        sh_down_out: torch.Tensor,
        moe_mid_f16: torch.Tensor,
        moe_down_f16: torch.Tensor,
        tile_exp: torch.Tensor,
        tile_off: torch.Tensor,
        tile_len: torch.Tensor,
        d_ntiles: torch.Tensor,
        stream_ptr: int,
        bufs: dict[str, torch.Tensor] | None = None,
    ) -> None:
        T = int(mixed_f16.shape[0])
        self._wmma_linear(mixed_f16, lw.router_q4, lw.router_sc, router_logits, stream_ptr)

        # Zero-sync GPU MoE tile builder: BM=128 + fused HIP route/bucket-sort + direct FP32 atomicAdd for T >= 1024
        use_atomic_128 = (T >= 1024 and bufs is not None)
        bm = 128 if use_atomic_128 else (64 if T >= 512 else 32)
        max_tiles = (T * 8) // bm + 256
        if use_atomic_128:
            sorted_tok = bufs["moe_sorted_tok"]
            sorted_w = bufs["moe_sorted_w"]
            self.lib.launch_i4_prefill_moe_route_sort(
                router_logits.data_ptr(), bufs["moe_top_exp"].data_ptr(), bufs["moe_top_w"].data_ptr(),
                bufs["moe_counts"].data_ptr(), bufs["moe_offsets"].data_ptr(), bufs["moe_cursor"].data_ptr(),
                sorted_tok.data_ptr(), sorted_w.data_ptr(),
                tile_exp.data_ptr(), tile_off.data_ptr(), tile_len.data_ptr(), d_ntiles.data_ptr(),
                T, bm, stream_ptr,
            )
        else:
            probs = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
            top_w, top_id = torch.topk(probs, k=8, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            flat_exp = top_id.reshape(-1)
            flat_w = top_w.reshape(-1)
            order = torch.argsort(flat_exp, stable=False)
            sorted_exp = flat_exp[order]
            sorted_tok = (order >> 3).to(torch.int32)
            sorted_w = flat_w[order].contiguous()
            counts = torch.bincount(sorted_exp, minlength=256).to(torch.int32)
            self.lib.launch_i4_build_moe_tiles(
                counts.data_ptr(), tile_exp.data_ptr(), tile_off.data_ptr(), tile_len.data_ptr(),
                d_ntiles.data_ptr(), bm, stream_ptr,
            )

        self.lib.launch_i4_wmma_moe_gate_up_silu(
            mixed_f16.data_ptr(), lw.exp_gu_q4.data_ptr(), lw.exp_gu_sc.data_ptr(),
            moe_mid_f16.data_ptr(), sorted_tok.data_ptr(),
            tile_exp.data_ptr(), tile_off.data_ptr(), tile_len.data_ptr(), d_ntiles.data_ptr(),
            max_tiles, bm, stream_ptr,
        )

        # Shared expert
        self._wmma_linear(mixed_f16, lw.sh_gu_q4, lw.sh_gu_sc, sh_gu_out, stream_ptr)
        _i4_shared_silu_f16_kernel[(T,)](sh_gu_out, sh_mid_f16, T, num_warps=4)

        if use_atomic_128:
            # Fused sh_dn * sigmoid(mixed_f16 @ sh_gate) -> delta_out directly (eliminates 67 MB sh_down_out R+W!)
            self.lib.launch_i4_prefill_shared_down_gated(
                mixed_f16.data_ptr(), lw.sh_gate_f32.data_ptr(), sh_mid_f16.data_ptr(),
                lw.sh_dn_q4.data_ptr(), lw.sh_dn_sc.data_ptr(), bufs["sh_gate_vec"].data_ptr(),
                delta_out.data_ptr(), T, stream_ptr,
            )
            self.lib.launch_i4_wmma_moe_down_atomic(
                moe_mid_f16.data_ptr(), lw.exp_dn_q4.data_ptr(), lw.exp_dn_sc.data_ptr(),
                delta_out.data_ptr(), sorted_tok.data_ptr(), sorted_w.data_ptr(),
                tile_exp.data_ptr(), tile_off.data_ptr(), tile_len.data_ptr(), d_ntiles.data_ptr(),
                max_tiles, stream_ptr,
            )
        else:
            self._wmma_linear(sh_mid_f16, lw.sh_dn_q4, lw.sh_dn_sc, sh_down_out, stream_ptr)
            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(T * 8, device=self.device, dtype=order.dtype)
            self.lib.launch_i4_wmma_moe_down(
                moe_mid_f16.data_ptr(), lw.exp_dn_q4.data_ptr(), lw.exp_dn_sc.data_ptr(),
                moe_down_f16.data_ptr(), sorted_w.data_ptr(),
                tile_exp.data_ptr(), tile_off.data_ptr(), tile_len.data_ptr(), d_ntiles.data_ptr(),
                max_tiles, bm, stream_ptr,
            )
            sg = torch.sigmoid(torch.matmul(mixed_f16.float(), lw.sh_gate_f32))
            _moe_gather_sum8_shared_kernel[(8, T)](
                moe_down_f16, inv_order.to(torch.int32), sh_down_out, sg, delta_out, T, N=2048, num_warps=4
            )

    def _prefill_chunk(
        self,
        state: _EngineState,
        chunk_ids: list[int],
        *,
        record_hidden_hc: bool = False,
        record_dflash_taps: bool = False,
        total_prompt_len: int = 0,
        compute_logits: bool = True,
    ) -> tuple[int, torch.Tensor, torch.Tensor | None]:
        """Run one prefill chunk (size T <= chunk_size). Returns (last_tok_argmax, last_hidden_hc, all_hidden_hc_f16)."""
        T = len(chunk_ids)
        pos0 = state.seq_len
        dev = self.device
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream

        tok_gpu = torch.tensor(chunk_ids, dtype=torch.int32, device=dev)
        bufs = self._get_prefill_bufs(T)
        streams = bufs["streams"]
        self.lib.launch_i4_fp16_embed(tok_gpu.data_ptr(), self.embed_w.data_ptr(), streams.data_ptr(), T, 1, stream_ptr)

        # Gather Engram FP8 rows (on GPU directly from 20 GB VRAM table, or host mmap fallback!)
        eng_ctx_before = list(state.engram_ctx)
        if not self.engram.on_gpu:
            eng_cpu = np.empty((T, 2048), dtype=np.uint8)
            self.engram.gather_batch_into(chunk_ids, eng_ctx_before, eng_cpu)
            eng_u8 = torch.from_numpy(eng_cpu).to(dev, non_blocking=True)
        else:
            eng_u8 = None
        # Update Engram context for next chunk
        if T >= 2:
            state.engram_ctx = [chunk_ids[-2], chunk_ids[-1]]
        elif T == 1:
            state.engram_ctx = [state.engram_ctx[-1], chunk_ids[0]]

        # Reuse preallocated chunk scratch buffers (0 repeated allocations across 32K chunks!)
        norm_f16 = bufs["norm_f16"]
        down_all = bufs["down_all"]
        down_act_f16 = bufs["down_act_f16"]
        inj = bufs["inj"]
        up_f32 = bufs["up_f32"]
        mixed_f16 = bufs["mixed_f16"]
        delta = bufs["delta"]
        qkvz = bufs["qkvz"]
        gdn_q = bufs["gdn_q"]
        gdn_k = bufs["gdn_k"]
        gdn_v = bufs["gdn_v"]
        gdn_beta = bufs["gdn_beta"]
        gdn_g = bufs["gdn_g"]
        gdn_core = bufs["gdn_core"]
        gdn_gated_f16 = bufs["gdn_gated_f16"]
        nc = (T + 31) // 32
        if T > 32:
            wy_W = bufs["wy_W"]
            wy_U = bufs["wy_U"]
            wy_Qd = bufs["wy_Qd"]
            wy_Ks = bufs["wy_Ks"]
            wy_QK = bufs["wy_QK"]
            wy_glexp = bufs["wy_glexp"]
        qsa_qkvg = bufs["qsa_qkvg"]
        qsa_qf16 = bufs["qsa_qf16"]
        qsa_gated_f16 = bufs["qsa_gated_f16"]
        router_logits = bufs["router_logits"]
        sh_gu_out = bufs["sh_gu_out"]
        sh_mid_f16 = bufs["sh_mid_f16"]
        sh_down_out = bufs["sh_down_out"]
        moe_mid_f16 = bufs["moe_mid_f16"]
        moe_down_f16 = bufs["moe_down_f16"]
        tile_exp = bufs["tile_exp"]
        tile_off = bufs["tile_off"]
        tile_len = bufs["tile_len"]
        d_ntiles = bufs["d_ntiles"]

        kv_len = pos0 + T
        dfl_taps_chunk = (
            torch.empty((T, len(self.dflash.target_layer_ids) * 2048), dtype=torch.float16, device=dev)
            if (record_dflash_taps and self.dflash is not None)
            else None
        )

        for i, lw in enumerate(self.layers):
            if i == 1:
                # Inject layer 0 MLP delta before PLE
                streams.view(T, 4, 2048).add_(delta.unsqueeze(1) * inj.unsqueeze(2))
                if self.engram.on_gpu:
                    eng_f16 = torch.empty((T, 2048), dtype=torch.float16, device=dev)
                    ctx_gpu = torch.tensor(eng_ctx_before[-2:], dtype=torch.int32, device=dev)
                    self.lib.launch_i4_gpu_engram_gather_dequant(
                        self.engram.table_gpu.data_ptr(), self.engram.lut_gpu.data_ptr(),
                        tok_gpu.data_ptr(), ctx_gpu.data_ptr(),
                        int(self.engram.eos),
                        int(self.engram.multipliers[0]), int(self.engram.multipliers[1]), int(self.engram.multipliers[2]),
                        self.engram.sizes_gpu.data_ptr(), self.engram.offsets_gpu.data_ptr(),
                        eng_f16.data_ptr(), 0, 0, 0, T, stream_ptr,
                    )
                else:
                    eng_f32 = torch.empty((T, 2048), dtype=torch.float32, device=dev)
                    self.lib.launch_i4_fp8_engram_dequant(
                        eng_u8.data_ptr(), self.engram.lut_gpu.data_ptr(), eng_f32.data_ptr(), T, stream_ptr
                    )
                    eng_f16 = eng_f32.to(torch.float16)
                ple_key = torch.empty((T, 8192), dtype=torch.float32, device=dev)
                ple_val = torch.empty((T, 2048), dtype=torch.float32, device=dev)
                self._wmma_linear(eng_f16, self.ple.key_q4, self.ple.key_sc, ple_key, stream_ptr)
                self._wmma_linear(eng_f16, self.ple.val_q4, self.ple.val_sc, ple_val, stream_ptr)
                ple_raw = torch.empty((T, 8192), dtype=torch.float32, device=dev)
                ple_normed = torch.empty((T, 8192), dtype=torch.float32, device=dev)
                _i4_engram_gate_norm_prefill_kernel[(4, T)](
                    ple_key, streams, ple_val,
                    self.ple.key_norm, self.ple.query_norm, self.ple.conv_norm,
                    ple_raw, ple_normed, T, num_warps=8,
                )
                _ple_conv_add_kernel[(32, T)](streams, ple_raw, ple_normed, state.ple_hist, self.ple.conv_w, T, num_warps=4)
                # Shift dilation=3 PLE conv history [9, 8192]
                if T >= 9:
                    state.ple_hist.copy_(ple_normed[T - 9 : T])
                else:
                    keep = 9 - T
                    state.ple_hist[:keep].copy_(state.ple_hist[T:9].clone())
                    state.ple_hist[keep:].copy_(ple_normed[:T])
                prev_delta, prev_inj = None, None
            else:
                prev_delta = None if i == 0 else delta
                prev_inj = None if i == 0 else inj

            # Attention HC
            self._prefill_hc(
                streams, prev_delta, prev_inj, lw.attn_hc, True,
                norm_f16, down_all, down_act_f16, inj, up_f32, mixed_f16, stream_ptr,
            )
            if dfl_taps_chunk is not None and i in self._dfl_tap_after_layer:
                tidx = self._dfl_tap_after_layer[i]
                dfl_taps_chunk[:, tidx * 2048 : (tidx + 1) * 2048].copy_(
                    streams.view(T, 4, 2048).mean(dim=1).to(torch.float16)
                )

            if lw.is_qsa:
                qi = self._qsa_layer_map[i]
                self._wmma_linear_f16(mixed_f16, lw.qkvg_q4, lw.qkvg_sc, qsa_qkvg, stream_ptr)
                _i4_qsa_norm_rope_dense_kv_kernel[(18, T)](
                    qsa_qkvg, lw.q_norm, lw.k_norm, self.cos_cache, self.sin_cache,
                    qsa_qf16, state.k_caches[qi], state.v_caches[qi], T, pos0, qkv_stride=9216, num_warps=4,
                )
                need_idx = (total_prompt_len > 2048 or kv_len > 2048) and lw.idx_qk_q4 is not None
                q_blk = None
                if need_idx:
                    idx_qk = bufs["idx_qk"]
                    idx_q_f16 = bufs["idx_q_f16"]
                    idx_q_blk = bufs["idx_q_blk"]
                    self._wmma_linear(mixed_f16, lw.idx_qk_q4, lw.idx_qk_sc, idx_qk, stream_ptr)
                    do_pool_q = 1 if (kv_len > 2048) else 0
                    self.lib.launch_i4_prefill_qsa_idx_norm_rope_pool(
                        idx_qk.data_ptr(), lw.idx_q_norm.data_ptr(), lw.idx_k_norm.data_ptr(),
                        self.cos_cache.data_ptr(), self.sin_cache.data_ptr(),
                        idx_q_f16.data_ptr(), state.idx_k_caches[qi].data_ptr(),
                        state.idx_k_grp_caches[qi].data_ptr(), idx_q_blk.data_ptr(),
                        T, pos0, do_pool_q, stream_ptr,
                    )
                    if do_pool_q:
                        q_blk = idx_q_blk

                if kv_len <= 2048 and T >= 64:
                    # GQA-8 packed causal FlashAttention + fused sigmoid gate (num_stages=2 -> 27.4 ms @ pp2048!)
                    BM_TOK = 16
                    GQA_BLK = 8
                    BN = 16
                    _i4_qsa_flash_attn_gqa_causal_kernel[(16 // GQA_BLK, (T + BM_TOK - 1) // BM_TOK)](
                        qsa_qf16, state.k_caches[qi], state.v_caches[qi], qsa_qkvg, qsa_gated_f16,
                        T, pos0, kv_len, scale=0.0625, BM_TOK=BM_TOK, GQA_BLK=GQA_BLK, BN=BN,
                        gate_stride=9216, gate_off=5120, num_warps=8, num_stages=2,
                    )
                elif kv_len > 2048 and q_blk is not None:
                    # Exact QSA SparseAttentionIndexer (token_budget=2048 -> 512 groups of 4 tokens, O(L) linear!)
                    # GQA-8 packed kernel with num_stages=2 (-44 ms/8K chunk!) + split causal on pos0==0 first 2048 toks!
                    IDX_BLK = 32
                    BM_TOK = 16
                    GQA_BLK = 8
                    BN = 16
                    n_grp_sel = 512
                    n_kgrp = (kv_len + 3) // 4
                    k_grp = state.idx_k_grp_caches[qi][:n_kgrp]  # [n_kgrp, 128] fp16 (pre-cached O(L)!)
                    if pos0 == 0 and T > 2048:
                        _i4_qsa_flash_attn_gqa_causal_kernel[(16 // GQA_BLK, 2048 // BM_TOK)](
                            qsa_qf16, state.k_caches[qi], state.v_caches[qi], qsa_qkvg, qsa_gated_f16,
                            2048, 0, 2048, scale=0.0625, BM_TOK=BM_TOK, GQA_BLK=GQA_BLK, BN=BN,
                            gate_stride=9216, gate_off=5120, num_warps=8, num_stages=2,
                        )
                        qb_start = 2048 // IDX_BLK  # 64
                        q_blk_s = q_blk[qb_start:]
                        n_qb_s = int(q_blk_s.shape[0])
                        T_s = T - 2048
                        sc_idx = torch.matmul(q_blk_s.reshape(n_qb_s * 4, 128), k_grp.T).view(n_qb_s, 4, n_kgrp).float() * 0.088388346
                        sc_idx = sc_idx.sum(dim=1)
                        blk_max_pos = (2048 + torch.arange(n_qb_s, device=dev) * IDX_BLK + (IDX_BLK - 1)).clamp(max=kv_len - 1)
                        k_grp_start = torch.arange(n_kgrp, device=dev) * 4
                        sc_idx.masked_fill_(k_grp_start[None, :] > blk_max_pos[:, None], -1e9)
                        top_grp = torch.topk(sc_idx, k=min(n_grp_sel, n_kgrp), dim=-1, sorted=False).indices.to(torch.int32).contiguous()
                        _i4_qsa_flash_attn_dense_sparse_kernel[(16 // GQA_BLK, (T_s + BM_TOK - 1) // BM_TOK)](
                            qsa_qf16[2048:], state.k_caches[qi], state.v_caches[qi], qsa_qkvg[2048:], top_grp, qsa_gated_f16[2048:],
                            T_s, 2048, kv_len, int(top_grp.shape[1]),
                            scale=0.0625, BM_TOK=BM_TOK, GQA_BLK=GQA_BLK, BN=BN, IDX_SHIFT=1,
                            gate_stride=9216, gate_off=5120, num_warps=8, num_stages=2,
                        )
                    else:
                        n_qb = int(q_blk.shape[0])
                        sc_idx = torch.matmul(q_blk.reshape(n_qb * 4, 128), k_grp.T).view(n_qb, 4, n_kgrp).float() * 0.088388346
                        sc_idx = sc_idx.sum(dim=1)  # [n_qb, n_kgrp]
                        blk_max_pos = (pos0 + torch.arange(n_qb, device=dev) * IDX_BLK + (IDX_BLK - 1)).clamp(max=kv_len - 1)
                        k_grp_start = torch.arange(n_kgrp, device=dev) * 4
                        sc_idx.masked_fill_(k_grp_start[None, :] > blk_max_pos[:, None], -1e9)
                        top_grp = torch.topk(sc_idx, k=min(n_grp_sel, n_kgrp), dim=-1, sorted=False).indices.to(torch.int32).contiguous()
                        _i4_qsa_flash_attn_dense_sparse_kernel[(16 // GQA_BLK, (T + BM_TOK - 1) // BM_TOK)](
                            qsa_qf16, state.k_caches[qi], state.v_caches[qi], qsa_qkvg, top_grp, qsa_gated_f16,
                            T, pos0, kv_len, int(top_grp.shape[1]),
                            scale=0.0625, BM_TOK=BM_TOK, GQA_BLK=GQA_BLK, BN=BN, IDX_SHIFT=1,
                            gate_stride=9216, gate_off=5120, num_warps=8, num_stages=2,
                        )
                else:
                    BM = 32
                    BN = 32
                    _i4_qsa_flash_attn_dense_causal_kernel[(16, (T + BM - 1) // BM)](
                        qsa_qf16, state.k_caches[qi], state.v_caches[qi], qsa_qkvg, qsa_gated_f16,
                        T, pos0, kv_len, scale=0.0625, BM=BM, BN=BN, gate_stride=9216, gate_off=5120, num_warps=4,
                    )
                self._wmma_linear(qsa_gated_f16, lw.o_q4, lw.o_sc, delta, stream_ptr)
            else:
                gi = self._gdn_layer_map[i]
                self._wmma_linear_f16(mixed_f16, lw.qkvz_q4, lw.qkvz_sc, qkvz, stream_ptr)
                if T >= 64:
                    self.lib.launch_i4_prefill_gdn_ab_beta_g(
                        mixed_f16.data_ptr(), lw.ab_f16_t.data_ptr(), lw.A_log.data_ptr(), lw.dt_bias.data_ptr(),
                        gdn_beta.data_ptr(), gdn_g.data_ptr(), T, stream_ptr,
                    )
                else:
                    ab_raw = torch.matmul(mixed_f16, lw.ab_f16_t.T).float()  # [T, 64]: 0..31=a, 32..63=b
                    a_raw = ab_raw[:, :32].contiguous()
                    b_raw = ab_raw[:, 32:].contiguous()
                    _gdn_beta_g_kernel[(T,)](b_raw, a_raw, lw.A_log, lw.dt_bias, gdn_beta, gdn_g, T, num_warps=2)
                self.lib.launch_i4_prefill_gdn_conv_tiled(
                    qkvz.data_ptr(), state.conv_states[gi].data_ptr(), lw.conv_w.data_ptr(),
                    gdn_q.data_ptr(), gdn_k.data_ptr(), gdn_v.data_ptr(), T, stream_ptr,
                )
                if T <= 32:
                    _i4_gdn_serial_short_kernel[(32, 4)](
                        gdn_q, gdn_k, gdn_v, gdn_beta, gdn_g, state.rec_states[gi], gdn_core, T, BV=32, num_warps=4
                    )
                else:
                    self.lib.launch_i4_gdn_wy_prep_c32(
                        gdn_q.data_ptr(), gdn_k.data_ptr(), gdn_v.data_ptr(),
                        gdn_beta.data_ptr(), gdn_g.data_ptr(),
                        wy_W.data_ptr(), wy_U.data_ptr(), wy_Qd.data_ptr(), wy_Ks.data_ptr(), wy_QK.data_ptr(),
                        wy_glexp.data_ptr(), T, nc, nc, stream_ptr,
                    )
                    _gdn_wy_recurrence_c32_kernel[(32, 4)](
                        wy_W, wy_U, wy_Qd, wy_Ks, wy_QK, wy_glexp, state.rec_states[gi], gdn_core, T, nc, nc, BV=32, num_warps=4
                    )
                _i4_gdn_out_norm_gate_f16_kernel[(32, T)](gdn_core, qkvz, lw.gdn_norm, gdn_gated_f16, T, num_warps=4)
                self._wmma_linear(gdn_gated_f16, lw.out_q4, lw.out_sc, delta, stream_ptr)

            # MLP HC + MoE + Shared
            self._prefill_hc(
                streams, delta, inj, lw.mlp_hc, True,
                norm_f16, down_all, down_act_f16, inj, up_f32, mixed_f16, stream_ptr,
            )
            self._prefill_moe_wmma(
                mixed_f16, lw, delta, router_logits, sh_gu_out, sh_mid_f16, sh_down_out,
                moe_mid_f16, moe_down_f16, tile_exp, tile_off, tile_len, d_ntiles, stream_ptr, bufs,
            )

        # Inject layer 39 MLP delta -> streams IS the exact final hidden_hc!
        streams.view(T, 4, 2048).add_(delta.unsqueeze(1) * inj.unsqueeze(2))
        extra_out = dfl_taps_chunk if dfl_taps_chunk is not None else (streams.to(torch.float16) if record_hidden_hc else None)
        last_h = streams[T - 1 : T].clone()

        # Run final HC + lm_head ONLY on the last chunk's final token!
        state.seq_len = kv_len
        if not compute_logits:
            return 0, last_h, extra_out
        self._streams[0].copy_(last_h[0])
        self._run_hc_decode(self._streams, None, self.final_hc, False, 1, stream_ptr)
        self.lib.launch_i4_gemv(
            self._qi_2k.data_ptr(), self._sc_2k.data_ptr(), self._sm_2k.data_ptr(),
            self.lm_head_q4.data_ptr(), self.lm_head_sc.data_ptr(), self._logits.data_ptr(),
            1, self.vocab_size, 2048, stream_ptr,
        )
        self.lib.launch_i4_argmax(
            self._logits.data_ptr(), self._p_val.data_ptr(), self._p_idx.data_ptr(), 0,
            self._out_tok.data_ptr(), self._out_max.data_ptr(), 1, self.vocab_size, stream_ptr,
        )
        next_tok = int(self._out_tok[0].item())
        return next_tok, last_h, extra_out

    def _prefill_mtp_kv_batched(self, state: _EngineState, tok_ids: list[int], all_h_f16: torch.Tensor) -> None:
        """Batched WMMA prefill of MTP KV cache for positions 0..S-1 (S = len(prompt) - 1)."""
        assert self.mtp is not None and state.mtp_k_cache is not None and state.mtp_v_cache is not None
        S = len(tok_ids) - 1
        if S <= 0:
            return
        dev = self.device
        mtp = self.mtp
        lw = mtp.layer
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream

        # Process in chunks of 2048 to cap temporary VRAM
        for start in range(0, S, 2048):
            end = min(S, start + 2048)
            M = end - start
            t_in = torch.tensor(tok_ids[start + 1 : end + 1], dtype=torch.int32, device=dev)
            e_raw = torch.empty((M, 2048), dtype=torch.float32, device=dev)
            self.lib.launch_i4_fp16_embed(t_in.data_ptr(), self.embed_w.data_ptr(), e_raw.data_ptr(), M, 0, stream_ptr)

            # RMSNorm(emb, 2048) and RMSNorm(hidden_hc, 8192)
            e_inv = torch.rsqrt(e_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            e_norm_f16 = (e_raw * e_inv * mtp.enorm_w.float()).to(torch.float16)

            h_raw = all_h_f16[start:end].float()  # [M, 8192]
            h_inv = torch.rsqrt(h_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h_norm_f16 = (h_raw * h_inv * mtp.hnorm_w.float()).to(torch.float16).reshape(M * 4, 2048)

            e_proj = torch.empty((M, 2048), dtype=torch.float32, device=dev)
            h_proj = torch.empty((M * 4, 2048), dtype=torch.float32, device=dev)
            self._wmma_linear(e_norm_f16, mtp.fc_emb_q4, mtp.fc_emb_sc, e_proj, stream_ptr)
            self._wmma_linear(h_norm_f16, mtp.fc_hid_q4, mtp.fc_hid_sc, h_proj, stream_ptr)
            mtp_streams = (h_proj.view(M, 4, 2048) + e_proj.unsqueeze(1)).reshape(M, 8192).contiguous()

            # MTP Attention HC -> qkv_proj -> k_norm+RoPE -> K/V cache (skip attention/MoE/lm_head!)
            norm_f16 = torch.empty((M, 8192), dtype=torch.float16, device=dev)
            down_all = torch.empty((M, 260), dtype=torch.float32, device=dev)
            down_act_f16 = torch.empty((M, 256), dtype=torch.float16, device=dev)
            inj = torch.empty((M, 4), dtype=torch.float32, device=dev)
            up_f32 = torch.empty((M, 8192), dtype=torch.float32, device=dev)
            mixed_f16 = torch.empty((M, 2048), dtype=torch.float16, device=dev)
            self._prefill_hc(
                mtp_streams, None, None, lw.attn_hc, True,
                norm_f16, down_all, down_act_f16, inj, up_f32, mixed_f16, stream_ptr,
            )
            qkv = torch.empty((M, 5120), dtype=torch.float32, device=dev)
            qf16 = torch.empty((M, 16, 256), dtype=torch.float16, device=dev)
            self._wmma_linear(mixed_f16, lw.qkv_q4, lw.qkv_sc, qkv, stream_ptr)
            _i4_qsa_norm_rope_dense_kv_kernel[(18, M)](
                qkv, lw.q_norm, lw.k_norm, mtp.cos_cache, mtp.sin_cache,
                qf16, state.mtp_k_cache, state.mtp_v_cache, M, start, qkv_stride=5120, num_warps=4,
            )

    def prefill(
        self,
        prompt_ids: list[int],
        *,
        chunk_size: int = 8192,
        fill_mtp_kv: bool = False,
        record_dflash_taps: bool = False,
    ) -> tuple[int, torch.Tensor]:
        """Reset state and prefill prompt_ids in chunks. Returns (first_generated_token, last_hidden_hc_or_taps)."""
        state = self._state
        state.reset(self.engram.eos)
        n = len(prompt_ids)
        assert n > 0 and n < self.max_seq
        need_all_h = bool(fill_mtp_kv and self.mtp is not None and n > 1)
        need_taps = bool(record_dflash_taps and self.dflash is not None)
        extra_parts: list[torch.Tensor] = []
        next_tok = 0
        last_h = torch.empty((1, 8192), dtype=torch.float32, device=self.device)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            chunk = prompt_ids[start:end]
            next_tok, last_h, part = self._prefill_chunk(
                state,
                chunk,
                record_hidden_hc=need_all_h,
                record_dflash_taps=need_taps,
                total_prompt_len=n,
                compute_logits=(end == n),
            )
            if (need_all_h or need_taps) and part is not None:
                extra_parts.append(part)
        if need_all_h:
            all_h = torch.cat(extra_parts, dim=0) if len(extra_parts) > 1 else extra_parts[0]
            self._prefill_mtp_kv_batched(state, prompt_ids, all_h)
        torch.cuda.synchronize(self.device)
        if need_taps:
            all_taps = torch.cat(extra_parts, dim=0) if len(extra_parts) > 1 else extra_parts[0]
            return next_tok, all_taps
        return next_tok, last_h

    # -----------------------------------------------------------------------
    # Plain HIP-Graph Decode (T=1)
    # -----------------------------------------------------------------------
    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        stop_ids: set[int] | None = None,
        chunk_size: int = 8192,
    ) -> dict[str, Any]:
        """Run chunked WMMA prefill + HIP-Graph T=1 decode."""
        if stop_ids is None:
            stop_ids = {248044, 248046}
        state = self._state
        long_ctx = (len(prompt_ids) + max_new_tokens > 384)
        # Ensure T=1 graph is captured BEFORE prefill so capture never mutates prompt state!
        if (long_ctx and self._graph_t1_long is None) or (not long_ctx and self._graph_t1 is None):
            self.warmup_graphs(max_k=1, long_ctx=long_ctx)
        t_pre0 = time.perf_counter()
        first_tok, _ = self.prefill(prompt_ids, chunk_size=chunk_size, fill_mtp_kv=False)
        prefill_s = time.perf_counter() - t_pre0

        graph_t1 = self._ensure_t1_graph(state, long_ctx=long_ctx)

        generated = [first_tok]
        if first_tok in stop_ids or max_new_tokens <= 1:
            return {
                "tokens": generated,
                "prefill_s": prefill_s,
                "decode_s": 0.0,
                "tok_s": 0.0,
                "new_tokens": len(generated),
            }

        cur_tok = first_tok
        pos = state.seq_len
        eng_np = self._h_engram_pin.numpy()

        t_dec0 = time.perf_counter()
        eng_on_gpu = self.engram.on_gpu
        meta_np = self._h_meta_np
        with torch.cuda.stream(self._graph_stream):
            for _ in range(max_new_tokens - 1):
                meta_np[0] = cur_tok
                if eng_on_gpu:
                    meta_np[8] = state.engram_ctx[-2]
                    meta_np[9] = state.engram_ctx[-1]
                else:
                    self.engram.gather_batch_into([cur_tok], state.engram_ctx, eng_np[:1])
                    self._d_engram_u8[:1].copy_(self._h_engram_pin[:1], non_blocking=True)
                meta_np[10] = pos
                self._d_meta[:11].copy_(self._h_meta_pin[:11], non_blocking=True)
                state.engram_ctx = [state.engram_ctx[-1], cur_tok]
                graph_t1.replay()
                self._h_out_tok_pin[:1].copy_(self._out_tok[:1], non_blocking=True)
                self._graph_stream.synchronize()
                nxt = int(self._h_out_tok_pin[0].item())
                pos += 1
                generated.append(nxt)
                cur_tok = nxt
                if cur_tok in stop_ids:
                    break
        decode_s = time.perf_counter() - t_dec0
        state.seq_len = pos
        n_dec = len(generated) - 1
        return {
            "tokens": generated,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tok_s": (n_dec / decode_s) if decode_s > 0 else 0.0,
            "ms_per_tok": (decode_s * 1000.0 / n_dec) if n_dec > 0 else 0.0,
            "new_tokens": len(generated),
        }

    # -----------------------------------------------------------------------
    # HIP-Graph MTP Speculative Decode (v64k + optional prob_thresh gate!)
    # -----------------------------------------------------------------------
    def warmup_graphs(self, max_k: int = 3, *, long_ctx: bool = False) -> None:
        """Pre-capture T=1, verify T=2..max_k+1, and MTP/DFlash2 draft HIP Graphs on clean state."""
        state = self._state
        state.reset(self.engram.eos)
        self._d_meta.zero_()
        self._d_engram_u8.zero_()
        self._ensure_t1_graph(state, long_ctx=long_ctx)
        need_verify = (self.mtp is not None) or (self.dflash is not None)
        if need_verify:
            for T in range(1, min(max_k + 1, 8) + 1):
                self._ensure_verify_graph(state, T, long_ctx=long_ctx)
        if self.mtp is not None:
            self._ensure_draft_graph(state)
            self._ensure_kv_only_graph(state)
        if self.dflash is not None:
            self._dfl_ctx_pos0.zero_()
            self._dfl_anchor_pos[0].fill_(8)
            self._dfl_anchor_id.zero_()
            for c in range(1, min(max_k + 1, 8) + 1):
                self._ensure_dflash_graph(state, c, long_ctx=long_ctx)
        state.reset(self.engram.eos)
        torch.cuda.synchronize(self.device)

    def generate_mtp(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        k: int = 1,
        prob_thresh: float = 0.0,
        kmin: int = 0,
        stop_ids: set[int] | None = None,
        chunk_size: int = 8192,
    ) -> dict[str, Any]:
        """Run chunked WMMA prefill + batched MTP KV prefill + HIP-Graph MTP speculative decode."""
        assert self.mtp is not None, "MTP weights not loaded"
        assert 1 <= k <= 3, "k must be in 1..3"
        if stop_ids is None:
            stop_ids = {248044, 248046}
        state = self._state
        long_ctx = (len(prompt_ids) + max_new_tokens > 384)
        v_cache = self._verify_graphs_long if long_ctx else self._verify_graphs
        # Ensure graphs exist BEFORE prefill so capture never pollutes prompt state!
        if self._draft_graph is None or (k + 1) not in v_cache or 1 not in v_cache:
            self.warmup_graphs(max_k=max(k, 3), long_ctx=long_ctx)

        t_pre0 = time.perf_counter()
        first_tok, last_h = self.prefill(prompt_ids, chunk_size=chunk_size, fill_mtp_kv=True)
        prefill_s = time.perf_counter() - t_pre0

        generated = [first_tok]
        if first_tok in stop_ids or max_new_tokens <= 1:
            return {
                "tokens": generated,
                "prefill_s": prefill_s,
                "decode_s": 0.0,
                "tok_s": 0.0,
                "new_tokens": len(generated),
                "target_calls": 0,
                "drafts_proposed": 0,
                "drafts_accepted": 0,
            }

        draft_graph = self._ensure_draft_graph(state)
        kv_only_graph = self._ensure_kv_only_graph(state)
        verify_graphs = {T: self._ensure_verify_graph(state, T, long_ctx=long_ctx) for T in range(1, k + 2)}

        cur_tok = first_tok
        pos = state.seq_len          # target next position (= L)
        mtp_kv_len = pos - 1         # MTP KV already holds positions 0..L-2
        pending_commit = 0           # deferred-commit count from previous verify step
        eng_np = self._h_engram_pin.numpy()

        # Seed MTP hidden state from prefill's last hidden_hc
        cur_target_h = last_h[0].clone()
        # Track accepted tokens whose MTP KV slots are still missing (when multiple tokens accepted!)
        mtp_pending_toks: list[int] = []
        mtp_pending_h: list[torch.Tensor] = []

        target_calls = 0
        drafts_proposed = 0
        drafts_accepted = 0

        t_dec0 = time.perf_counter()
        eng_on_gpu = self.engram.on_gpu
        meta_np = self._h_meta_np
        with torch.cuda.stream(self._graph_stream):
            while len(generated) < max_new_tokens:
                rem = max_new_tokens - len(generated)
                step_k = min(k, rem - 1) if rem > 1 else 0

                # 1. Ultra-fast ~0.06 ms KV-only catch-up for intermediate accepted positions!
                while mtp_pending_toks:
                    ptok = mtp_pending_toks.pop(0)
                    ph = mtp_pending_h.pop(0)
                    meta_np[15] = ptok
                    meta_np[16] = mtp_kv_len
                    self._d_meta[15:17].copy_(self._h_meta_pin[15:17], non_blocking=True)
                    self._mtp_h_in[0].copy_(ph)
                    kv_only_graph.replay()
                    mtp_kv_len += 1

                # 2. Propose up to step_k draft tokens (with optional prob_thresh early stop!)
                draft_toks: list[int] = []
                if step_k > 0:
                    meta_np[15] = cur_tok
                    meta_np[16] = pos - 1
                    self._d_meta[15:17].copy_(self._h_meta_pin[15:17], non_blocking=True)
                    self._mtp_h_in[0].copy_(cur_target_h)
                    draft_graph.replay()
                    self._h_mtp_out_pin.copy_(self._mtp_out_packed, non_blocking=True)
                    mtp_kv_len = pos  # slot pos-1 now populated!

                    if not eng_on_gpu:
                        self.engram.gather_batch_into([cur_tok], state.engram_ctx, eng_np[:1])

                    self._graph_stream.synchronize()
                    d0 = int(self._h_mtp_out_pin[0].item())
                    p0 = float(self._h_mtp_out_pin[1:2].view(torch.float32).item())

                    if prob_thresh <= 0.0 or kmin >= 1 or p0 >= prob_thresh:
                        draft_toks.append(d0)
                        prev_d = d0
                        d_pos = pos
                        for j in range(1, step_k):
                            meta_np[15] = prev_d
                            meta_np[16] = d_pos
                            self._d_meta[15:17].copy_(self._h_meta_pin[15:17], non_blocking=True)
                            self._mtp_h_in[0].copy_(self._mtp_h_out[0])
                            draft_graph.replay()
                            self._h_mtp_out_pin.copy_(self._mtp_out_packed, non_blocking=True)
                            self._graph_stream.synchronize()
                            dj = int(self._h_mtp_out_pin[0].item())
                            pj = float(self._h_mtp_out_pin[1:2].view(torch.float32).item())
                            if prob_thresh > 0.0 and j >= kmin and pj < prob_thresh:
                                break
                            draft_toks.append(dj)
                            prev_d = dj
                            d_pos += 1
                elif not eng_on_gpu:
                    self.engram.gather_batch_into([cur_tok], state.engram_ctx, eng_np[:1])

                # 3. Prepare verify batch: [cur_tok, *draft_toks] (size T = 1 + len(draft_toks))
                T = 1 + len(draft_toks)
                meta_np[0] = cur_tok
                for j, dt in enumerate(draft_toks):
                    meta_np[j + 1] = dt
                if eng_on_gpu:
                    meta_np[8] = state.engram_ctx[-2]
                    meta_np[9] = state.engram_ctx[-1]
                else:
                    if T > 1:
                        self.engram.gather_batch_into(
                            draft_toks, [state.engram_ctx[-1], cur_tok], eng_np[1:T]
                        )
                    self._d_engram_u8[:T].copy_(self._h_engram_pin[:T], non_blocking=True)
                meta_np[10] = pos
                meta_np[11] = pending_commit
                self._d_meta[:12].copy_(self._h_meta_pin[:12], non_blocking=True)

                # 4. Run HIP-Graph deferred-commit Target Verification!
                verify_graphs[T].replay()
                self._h_out_tok_pin[:T].copy_(self._out_tok[:T], non_blocking=True)
                self._graph_stream.synchronize()
                target_calls += 1
                drafts_proposed += len(draft_toks)

                # 5. Exact lossless greedy verification
                pred = [int(self._h_out_tok_pin[j].item()) for j in range(T)]
                n_acc = 0
                for j, dt in enumerate(draft_toks):
                    if pred[j] == dt:
                        n_acc += 1
                    else:
                        break
                drafts_accepted += n_acc

                # Accepted batch tokens fed to target were batch[0..n_acc] (count = n_acc + 1)
                # Newly emitted tokens are pred[0..n_acc] (count = n_acc + 1):
                #   pred[0..n_acc-1] == draft_toks[0..n_acc-1], and pred[n_acc] is the bonus/corrected token!
                n_emit = min(n_acc + 1, max_new_tokens - len(generated))
                hit_stop = False
                for j in range(n_emit):
                    tok_out = pred[j]
                    generated.append(tok_out)
                    if tok_out in stop_ids:
                        hit_stop = True
                        break
                if hit_stop or len(generated) >= max_new_tokens:
                    pos += n_acc + 1
                    pending_commit = n_acc + 1
                    break

                # Update Engram context for the n_acc + 1 verified input tokens [cur_tok, draft_toks[:n_acc]]
                verified_inputs = [cur_tok] + draft_toks[:n_acc]
                if len(verified_inputs) >= 2:
                    state.engram_ctx = [verified_inputs[-2], verified_inputs[-1]]
                else:
                    state.engram_ctx = [state.engram_ctx[-1], verified_inputs[0]]

                # Update target position, deferred commit count, and MTP hidden states!
                # Target outputs hidden_hc in self._streams[0..n_acc] for positions [pos .. pos + n_acc]!
                # Position pos + n_acc produced bonus token `next_tok = pred[n_acc]`.
                # Any intermediate accepted positions [pos .. pos + n_acc - 1] need MTP KV updated before next draft!
                if n_acc > 0:
                    for j in range(n_acc):
                        mtp_pending_toks.append(draft_toks[j])
                        mtp_pending_h.append(self._streams[j].clone())
                cur_target_h.copy_(self._streams[n_acc])
                cur_tok = pred[n_acc]
                pos += n_acc + 1
                pending_commit = n_acc + 1

        decode_s = time.perf_counter() - t_dec0
        state.seq_len = pos
        n_dec = len(generated) - 1
        return {
            "tokens": generated,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tok_s": (n_dec / decode_s) if decode_s > 0 else 0.0,
            "ms_per_tok": (decode_s * 1000.0 / n_dec) if n_dec > 0 else 0.0,
            "new_tokens": len(generated),
            "target_calls": target_calls,
            "drafts_proposed": drafts_proposed,
            "drafts_accepted": drafts_accepted,
            "accept_rate": (drafts_accepted / drafts_proposed) if drafts_proposed > 0 else 0.0,
            "tok_per_call": (n_dec / target_calls) if target_calls > 0 else 0.0,
        }

    # -----------------------------------------------------------------------
    # HIP-Graph DFlash2 Block-Diffusion Speculative Decode (v64k + :k:t:m1!)
    # -----------------------------------------------------------------------
    def generate_dflash2(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 256,
        k: int = 7,
        prob_thresh: float = 0.6,
        kmin: int = 1,
        stop_ids: set[int] | None = None,
        chunk_size: int = 8192,
    ) -> dict[str, Any]:
        """Run chunked WMMA prefill (recording 5-layer taps) + HIP-Graph DFlash2 block speculative decode."""
        assert self.dflash is not None, "DFlash2 weights not loaded"
        assert 1 <= k <= self.dflash.slots, f"k must be in 1..{self.dflash.slots}"
        if stop_ids is None:
            stop_ids = {248044, 248046}
        state = self._state
        long_ctx = (len(prompt_ids) + max_new_tokens > 384)
        v_cache = self._verify_graphs_long if long_ctx else self._verify_graphs
        d_cache = self._dflash_graphs_long if long_ctx else self._dflash_graphs
        if (k + 1) not in v_cache or (k + 1) not in d_cache:
            self.warmup_graphs(max_k=max(k, self.dflash.slots), long_ctx=long_ctx)

        t_pre0 = time.perf_counter()
        first_tok, prompt_taps = self.prefill(prompt_ids, chunk_size=chunk_size, record_dflash_taps=True)
        prefill_s = time.perf_counter() - t_pre0

        generated = [first_tok]
        if first_tok in stop_ids or max_new_tokens <= 1:
            return {
                "tokens": generated,
                "prefill_s": prefill_s,
                "decode_s": 0.0,
                "tok_s": 0.0,
                "ms_per_tok": 0.0,
                "new_tokens": len(generated),
                "target_calls": 0,
                "drafts_proposed": 0,
                "drafts_accepted": 0,
            }

        pos = state.seq_len
        # Initial DFlash2 context KV prefill + first 7-token block draft (before timed decode loop, matching AMD harness!)
        d_ids, d_conf = self._dflash_prefill_and_first_draft(state, prompt_taps, first_tok, pos, long_ctx=long_ctx)

        verify_graphs = {T: self._ensure_verify_graph(state, T, long_ctx=long_ctx) for T in range(1, k + 2)}
        dflash_graphs = {c: self._ensure_dflash_graph(state, c, long_ctx=long_ctx) for c in range(1, k + 2)}

        cur_tok = first_tok
        pending_commit = 0
        eng_np = self._h_engram_pin.numpy()

        target_calls = 0
        drafts_proposed = 0
        drafts_accepted = 0
        offered_at = [0] * (k + 1)
        accepted_at = [0] * (k + 1)

        t_dec0 = time.perf_counter()
        eng_on_gpu = self.engram.on_gpu
        meta_np = self._h_meta_np
        with torch.cuda.stream(self._graph_stream):
            while len(generated) < max_new_tokens:
                rem = max_new_tokens - len(generated)
                step_k = min(k, rem - 1) if rem > 1 else 0

                # 1. Adaptive prefix cut at first slot >= kmin with selector conf < prob_thresh (exact :k:t:m1 rule!)
                draft_toks: list[int] = []
                for j in range(step_k):
                    if prob_thresh > 0.0 and j >= kmin and d_conf[j] < prob_thresh:
                        break
                    draft_toks.append(d_ids[j])

                # 2. Run Target Verify T HIP Graph (single packed 48B H2D metadata copy -> ZERO .fill_() launches!)
                T = 1 + len(draft_toks)
                batch_toks = [cur_tok] + draft_toks
                for j, bt in enumerate(batch_toks):
                    meta_np[j] = bt
                if eng_on_gpu:
                    meta_np[8] = state.engram_ctx[-2]
                    meta_np[9] = state.engram_ctx[-1]
                else:
                    self.engram.gather_batch_into(batch_toks, state.engram_ctx, eng_np[:T])
                    self._d_engram_u8[:T].copy_(self._h_engram_pin[:T], non_blocking=True)
                meta_np[10] = pos
                meta_np[11] = pending_commit
                self._d_meta[:12].copy_(self._h_meta_pin[:12], non_blocking=True)

                verify_graphs[T].replay()
                self._h_out_tok_pin[:T].copy_(self._out_tok[:T], non_blocking=True)
                self._graph_stream.synchronize()
                target_calls += 1
                drafts_proposed += len(draft_toks)

                # 3. Exact lossless greedy verification
                pred = [int(self._h_out_tok_pin[j].item()) for j in range(T)]
                n_acc = 0
                for j, dt in enumerate(draft_toks):
                    offered_at[j + 1] += 1
                    if pred[j] == dt:
                        n_acc += 1
                        accepted_at[j + 1] += 1
                    else:
                        break
                drafts_accepted += n_acc

                n_emit = min(n_acc + 1, max_new_tokens - len(generated))
                hit_stop = False
                for j in range(n_emit):
                    tok_out = pred[j]
                    generated.append(tok_out)
                    if tok_out in stop_ids:
                        hit_stop = True
                        break
                if hit_stop or len(generated) >= max_new_tokens:
                    pos += n_acc + 1
                    pending_commit = n_acc + 1
                    break

                # Update Engram context for the c = n_acc + 1 verified input tokens
                c = n_acc + 1
                verified_inputs = batch_toks[:c]
                if c >= 2:
                    state.engram_ctx = [verified_inputs[-2], verified_inputs[-1]]
                else:
                    state.engram_ctx = [state.engram_ctx[-1], verified_inputs[0]]

                next_anchor = pred[n_acc]
                new_pos = pos + c

                # 4. Run HIP-Graph DFlash2 drafter on the c accepted taps already sitting in self._dfl_taps[:c]!
                meta_np[12] = pos
                meta_np[13] = new_pos
                meta_np[14] = next_anchor
                self._d_meta[12:15].copy_(self._h_meta_pin[12:15], non_blocking=True)
                dflash_graphs[c].replay()
                self._h_dfl_out_pin.copy_(self._dfl_out_packed, non_blocking=True)
                self._graph_stream.synchronize()
                d_ids = self._h_dfl_ids_pin.tolist()
                d_conf = self._h_dfl_conf_pin.tolist()

                cur_tok = next_anchor
                pos = new_pos
                pending_commit = c

        decode_s = time.perf_counter() - t_dec0
        state.seq_len = pos
        n_dec = len(generated) - 1
        return {
            "tokens": generated,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tok_s": (n_dec / decode_s) if decode_s > 0 else 0.0,
            "ms_per_tok": (decode_s * 1000.0 / n_dec) if n_dec > 0 else 0.0,
            "new_tokens": len(generated),
            "target_calls": target_calls,
            "drafts_proposed": drafts_proposed,
            "drafts_accepted": drafts_accepted,
            "accept_rate": (drafts_accepted / drafts_proposed) if drafts_proposed > 0 else 0.0,
            "tok_per_call": (n_dec / target_calls) if target_calls > 0 else 0.0,
            "slot_accept": [round(accepted_at[j] / offered_at[j], 3) if offered_at[j] else 0.0 for j in range(1, k + 1)],
        }

    def close(self) -> None:
        self.engram.close()
