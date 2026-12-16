# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""RDNA3.5 WMMA chunked prefill engine for FlagMega hybrid GDN/QSA MoE Q4_K_M artifacts.

Combines native RDNA3.5 INT8 WMMA (``v_wmma_i32_16x16x16_iu8``, 118 TOPS) HIP kernels
for Q4_K/Q6_K token-grouped MoE and large-M dense projections with fused Triton WMMA
kernels for Hyper-Connections, Chunked WY GDN linear attention, QSA FlashAttention, and PLE.

Reads weights zero-copy from ``rt._pool_values["rdata"]`` and updates the exact
``HostStagedDecodeState`` for seamless prefill -> decode-1 handoff.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import triton
import triton.language as tl

from flagmega.artifacts.manifest import resolve_artifact_path


# ---------------------------------------------------------------------------
# 0. Native RDNA3.5 INT8 WMMA HIP Library Loader (auto-cached, graceful fallback)
# ---------------------------------------------------------------------------

_HIP_LIB_CACHE: ctypes.CDLL | None = None
_HIP_LIB_PROBED = False


def _load_amd_wmma_hip_lib() -> ctypes.CDLL | None:
    global _HIP_LIB_CACHE, _HIP_LIB_PROBED
    if _HIP_LIB_PROBED:
        return _HIP_LIB_CACHE
    _HIP_LIB_PROBED = True

    src_path = Path(__file__).with_name("amd_wmma_hip.cpp")
    if not src_path.exists():
        return None

    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
    cache_dir = Path(os.environ.get("FLAGMEGA_CACHE_DIR", Path.home() / ".cache" / "flagmega"))
    so_path = cache_dir / f"libflagmega_amd_wmma_{src_hash}.so"

    if not so_path.exists():
        hipcc = os.environ.get("FLAGMEGA_HIPCC") or os.environ.get("HIPCC") or shutil.which("hipcc")
        if hipcc is not None and Path(hipcc).exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_so = so_path.with_suffix(".tmp.so")
            res = subprocess.run(
                [hipcc, "-shared", "-fPIC", "-O3", "-ffast-math", "--offload-arch=gfx1151",
                 str(src_path), "-o", str(tmp_so)],
                capture_output=True, text=True,
            )
            if res.returncode == 0 and tmp_so.exists():
                tmp_so.replace(so_path)

    if not so_path.exists():
        env_so = os.environ.get("FLAGMEGA_AMD_WMMA_SO", "")
        if env_so and Path(env_so).exists():
            so_path = Path(env_so)
        else:
            return None

    lib = ctypes.CDLL(str(so_path))
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    lib.launch_moe_route_sort_tiles.argtypes = [c_vp] * 12 + [c_i, c_i, c_vp]
    lib.launch_dense_q4k_f16_wmma.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp]
    lib.launch_dense_q6k_f16_wmma.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp]
    lib.launch_dense_q4k_gate_up_silu_f16_wmma.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp]
    lib.launch_moe_gate_up_q4k_f16_wmma.argtypes = [c_vp] * 9 + [c_i] * 4 + [c_vp]
    lib.launch_moe_down_q4k_f16_wmma.argtypes = [c_vp] * 8 + [c_i] * 5 + [c_vp]
    lib.launch_moe_down_q6k_f16_wmma.argtypes = [c_vp] * 8 + [c_i] * 5 + [c_vp]
    lib.launch_hc_inject_norm_hip.argtypes = [c_vp] * 5 + [c_i, c_vp]
    lib.launch_hc_inject_norm_bf16_hip.argtypes = [c_vp] * 5 + [c_i, c_vp]
    lib.launch_hc_up_collapse_bf16_wmma.argtypes = [c_vp] * 6 + [c_i, c_vp]
    lib.launch_qsa_write_paged_kv_hip.argtypes = [c_vp] * 7 + [c_i] * 3 + [c_vp]
    _HIP_LIB_CACHE = lib
    return lib


# ---------------------------------------------------------------------------
# 1. Triton RDNA3.5 WMMA Kernels (Embed / PLE / HC / Q4_K / Q6_K / WY-GDN / QSA)
# ---------------------------------------------------------------------------

@triton.jit
def _q4_k_embed_batch_kernel(tok_ptr, w_ptr, out_ptr, T, H: tl.constexpr):
    """Dequantize Q4_K token embeddings for T tokens and replicate across 4 HC streams."""
    tid = tl.program_id(0)
    blk = tl.program_id(1)
    if tid >= T:
        return
    token_id = tl.load(tok_ptr + tid).to(tl.int64)
    row_bytes: tl.constexpr = (H // 256) * 144
    base = token_id * row_bytes + blk * 144
    u32 = w_ptr.to(tl.pointer_type(tl.uint32))
    u8 = w_ptr.to(tl.pointer_type(tl.uint8))
    h_idx = base // 4
    h0 = tl.load(u32 + h_idx)
    h1 = tl.load(u32 + h_idx + 1)
    h2 = tl.load(u32 + h_idx + 2)
    h3 = tl.load(u32 + h_idx + 3)
    d = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    dmin = (h0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    p = tl.arange(0, 4)[:, None]
    b = tl.arange(0, 32)[None, :]
    shift_pair = (p % 2) * 16
    s0p, s1p, s2p = h1 >> shift_pair, h2 >> shift_pair, h3 >> shift_pair
    s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
    s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
    low_pair = p < 2
    sc_e = tl.where(low_pair, s0e & 0x3F, (s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32)
    mn_e = tl.where(low_pair, s1e & 0x3F, (s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
    sc_o = tl.where(low_pair, s0o & 0x3F, (s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32)
    mn_o = tl.where(low_pair, s1o & 0x3F, (s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
    qb = tl.load(u8 + base + 16 + p * 32 + b)
    lo = (qb & 0x0F).to(tl.float32) * (d * sc_e) - (dmin * mn_e)
    hi = ((qb >> 4) & 0x0F).to(tl.float32) * (d * sc_o) - (dmin * mn_o)
    lo_f = lo.to(tl.bfloat16).to(tl.float32)
    hi_f = hi.to(tl.bfloat16).to(tl.float32)
    for s in tl.static_range(4):
        ob = (tid.to(tl.int64) * 4 + s) * H + blk * 256
        tl.store(out_ptr + ob + p * 64 + b, lo_f)
        tl.store(out_ptr + ob + p * 64 + 32 + b, hi_f)


@triton.jit
def _q5_0_dequant_ple_kernel(raw_ptr, out_f16_ptr, T):
    """Dequantize [T, 16, 88] Q5_0 PLE rows directly -> [T, 2048] fp16."""
    tid = tl.program_id(0)
    head = tl.program_id(1)
    if tid >= T:
        return
    head_base = (tid.to(tl.int64) * 16 + head) * 88
    feat = tl.arange(0, 128)
    blk = feat // 32
    lane = feat % 32
    b_off = head_base + blk * 22
    u8 = raw_ptr.to(tl.pointer_type(tl.uint8))
    d_lo = tl.load(u8 + b_off).to(tl.uint16)
    d_hi = tl.load(u8 + b_off + 1).to(tl.uint16)
    d = ((d_hi << 8) | d_lo).to(tl.float16, bitcast=True).to(tl.float32)
    qh_b = tl.load(u8 + b_off + 2 + lane // 8).to(tl.int32)
    hi = ((qh_b >> (lane % 8)) & 1) << 4
    packed = tl.load(u8 + b_off + 6 + (lane % 16)).to(tl.int32)
    lo = tl.where(lane < 16, packed & 0xF, packed >> 4)
    val = (d * ((lo | hi) - 16).to(tl.float32)).to(tl.bfloat16).to(tl.float16)
    tl.store(out_f16_ptr + tid.to(tl.int64) * 2048 + head * 128 + feat, val)


@triton.jit
def _ple_gate_and_norm_kernel(
    key_ptr, streams_ptr, val_ptr,
    wk_ptr, wq_ptr, wc_ptr,
    raw_out_ptr, normed_out_ptr, T,
):
    """Fused PLE key/query RMSNorm + signed-sqrt gate + raw + conv-input RMSNorm, grid=(4, T)."""
    s = tl.program_id(0)
    tid = tl.program_id(1)
    c = tl.arange(0, 2048)
    off = (tid.to(tl.int64) * 4 + s) * 2048 + c
    k = tl.load(key_ptr + off)
    q = tl.load(streams_ptr + off)
    k_inv = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 2048.0) + 1e-6)
    q_inv = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 2048.0) + 1e-6)
    kn = k * k_inv * tl.load(wk_ptr + s * 2048 + c)
    qn = q * q_inv * tl.load(wq_ptr + s * 2048 + c)
    dot = tl.sum(kn * qn, axis=0) * 0.02209708691207961  # 2048**-0.5
    root = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    signed = tl.where(dot > 0.0, root, tl.where(dot < 0.0, -root, 0.0))
    gate = tl.sigmoid(signed)
    v = tl.load(val_ptr + tid.to(tl.int64) * 2048 + c)
    raw = gate * v
    tl.store(raw_out_ptr + off, raw)
    r_inv = tl.rsqrt(tl.sum(raw * raw, axis=0) * (1.0 / 2048.0) + 1e-6)
    normed = raw * r_inv * tl.load(wc_ptr + s * 2048 + c)
    tl.store(normed_out_ptr + off, normed)


@triton.jit
def _ple_conv_add_kernel(streams_ptr, raw_ptr, normed_ptr, hist_ptr, cw_ptr, T):
    """Fused PLE dilation=3 4-tap conv1d + silu + in-place streams += raw + conv_act, grid=(32, T)."""
    blk = tl.program_id(0)  # 0..31 -> 256 cols of 8192
    tid = tl.program_id(1)
    ch = blk * 256 + tl.arange(0, 256)
    w0 = tl.load(cw_ptr + ch * 4 + 0)
    w1 = tl.load(cw_ptr + ch * 4 + 1)
    w2 = tl.load(cw_ptr + ch * 4 + 2)
    w3 = tl.load(cw_ptr + ch * 4 + 3)

    x3 = tl.load(normed_ptr + tid.to(tl.int64) * 8192 + ch)
    if tid >= 3:
        x2 = tl.load(normed_ptr + (tid - 3).to(tl.int64) * 8192 + ch)
    else:
        x2 = tl.load(hist_ptr + (6 + tid) * 8192 + ch)
    if tid >= 6:
        x1 = tl.load(normed_ptr + (tid - 6).to(tl.int64) * 8192 + ch)
    else:
        x1 = tl.load(hist_ptr + (3 + tid) * 8192 + ch)
    if tid >= 9:
        x0 = tl.load(normed_ptr + (tid - 9).to(tl.int64) * 8192 + ch)
    else:
        x0 = tl.load(hist_ptr + tid * 8192 + ch)

    y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
    y = y * tl.sigmoid(y)
    off = tid.to(tl.int64) * 8192 + ch
    s_val = tl.load(streams_ptr + off)
    r_val = tl.load(raw_ptr + off)
    tl.store(streams_ptr + off, s_val + r_val + y)


@triton.jit
def _hc_norm_bf16_kernel(streams_ptr, w_ptr, norm_bf16_ptr, T):
    """Fused grouped RMSNorm (4x2048) -> BF16 only, grid=(4, T)."""
    s = tl.program_id(0)
    tid = tl.program_id(1)
    c = tl.arange(0, 2048)
    off = (tid.to(tl.int64) * 4 + s) * 2048 + c
    x = tl.load(streams_ptr + off)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 2048.0) + 1e-6)
    w = tl.load(w_ptr + s * 2048 + c) + 1.0
    tl.store(norm_bf16_ptr + off, (x * inv_rms * w).to(tl.bfloat16))


@triton.jit
def _hc_inject_and_norm_kernel(streams_ptr, delta_ptr, inj_ptr, w_ptr, norm_bf16_ptr, T):
    """Fused hyper_inject + grouped RMSNorm -> BF16 only, grid=(4, T)."""
    s = tl.program_id(0)
    tid = tl.program_id(1)
    c = tl.arange(0, 2048)
    off = (tid.to(tl.int64) * 4 + s) * 2048 + c
    g = tl.load(inj_ptr + tid.to(tl.int64) * 4 + s)
    d = tl.load(delta_ptr + tid.to(tl.int64) * 2048 + c)
    x = tl.load(streams_ptr + off) + d * g
    tl.store(streams_ptr + off, x)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 2048.0) + 1e-6)
    w = tl.load(w_ptr + s * 2048 + c) + 1.0
    tl.store(norm_bf16_ptr + off, (x * inv_rms * w).to(tl.bfloat16))


@triton.jit
def _hc_gate_collapse_kernel(
    norm_bf16_ptr, up_bf16_ptr, out_ptr, out_f16_ptr, out_bf16_ptr, T,
    WRITE_F32: tl.constexpr, WRITE_BF16: tl.constexpr,
):
    """Fused sigmoid(up) * norm_bf16 -> sum*0.25 -> selective fp32/fp16/bf16 outputs, grid=(8, T)."""
    blk = tl.program_id(0)
    tid = tl.program_id(1)
    c = blk * 256 + tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    for s in tl.static_range(4):
        off = (tid.to(tl.int64) * 4 + s) * 2048 + c
        n = tl.load(norm_bf16_ptr + off).to(tl.float32)
        u = tl.load(up_bf16_ptr + off).to(tl.float32)
        acc += n * tl.sigmoid(u)
    y = acc * 0.25
    out_off = tid.to(tl.int64) * 2048 + c
    if WRITE_F32:
        tl.store(out_ptr + out_off, y)
    tl.store(out_f16_ptr + out_off, y.to(tl.float16))
    if WRITE_BF16:
        tl.store(out_bf16_ptr + out_off, y.to(tl.bfloat16))


@triton.jit
def _hc_down_gate_kernel(down_all_ptr, down_act_ptr, inj_out_ptr, T, HAS_INJ: tl.constexpr):
    """Fused silu(down * 0.25)->bf16 + optional sigmoid(inj * 0.25)*2.0->fp32."""
    tid = tl.program_id(0)
    k = tl.arange(0, 256)
    stride: tl.constexpr = 260 if HAS_INJ else 256
    base = tid.to(tl.int64) * stride
    d = tl.load(down_all_ptr + base + k).to(tl.float32) * 0.25
    tl.store(down_act_ptr + tid.to(tl.int64) * 256 + k, (d * tl.sigmoid(d)).to(tl.bfloat16))
    if HAS_INJ:
        j = tl.arange(0, 4)
        inj = tl.load(down_all_ptr + base + 256 + j).to(tl.float32) * 0.25
        tl.store(inj_out_ptr + tid.to(tl.int64) * 4 + j, tl.sigmoid(inj) * 2.0)


@triton.jit
def _q4_k_wmma_gemm_kernel(
    a_ptr, w_ptr, c_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Fast u8 Q4_K + packed FP16 dequant + FP16 WMMA GEMM (MALL-cached)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < M
    row_bytes: tl.constexpr = (K // 256) * 144
    row_offs = rn.to(tl.int64) * row_bytes
    k32 = tl.arange(0, 32)
    u32 = w_ptr.to(tl.pointer_type(tl.uint32))
    u8 = w_ptr.to(tl.pointer_type(tl.uint8))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_blk in tl.range(0, K // 256):
        base = row_offs + (k_blk * 144).to(tl.int64)
        h_idx = base // 4
        h0 = tl.load(u32 + h_idx)
        h1 = tl.load(u32 + h_idx + 1)
        h2 = tl.load(u32 + h_idx + 2)
        h3 = tl.load(u32 + h_idx + 3)
        d = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        dmin = (h0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        for sub_pair in tl.static_range(4):
            shift_pair = (sub_pair % 2) * 16
            s0p, s1p, s2p = h1 >> shift_pair, h2 >> shift_pair, h3 >> shift_pair
            s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
            s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
            if sub_pair < 2:
                sc_e, mn_e = (s0e & 0x3F).to(tl.float32), (s1e & 0x3F).to(tl.float32)
                sc_o, mn_o = (s0o & 0x3F).to(tl.float32), (s1o & 0x3F).to(tl.float32)
            else:
                sc_e, mn_e = ((s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32), ((s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
                sc_o, mn_o = ((s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32), ((s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
            dsc_e = (d * sc_e).to(tl.float16)[:, None]
            dmn_e = (dmin * mn_e).to(tl.float16)[:, None]
            dsc_o = (d * sc_o).to(tl.float16)[:, None]
            dmn_o = (dmin * mn_o).to(tl.float16)[:, None]
            qb = tl.load(u8 + base[:, None] + 16 + sub_pair * 32 + k32[None, :])
            k_base = k_blk * 256 + sub_pair * 64
            a_lo = tl.load(a_ptr + rm[:, None] * K + (k_base + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a_lo, tl.trans((qb & 0x0F).to(tl.float16) * dsc_e - dmn_e), acc)
            a_hi = tl.load(a_ptr + rm[:, None] * K + (k_base + 32 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a_hi, tl.trans(((qb >> 4) & 0x0F).to(tl.float16) * dsc_o - dmn_o), acc)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc, mask=m_mask[:, None])


@triton.jit
def _q4_k_gate_up_silu_kernel(
    a_ptr, wg_ptr, wu_ptr, out_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Fused Q4_K gate + up + silu -> fp16 for shared expert."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < M
    row_bytes: tl.constexpr = (K // 256) * 144
    row_offs = rn.to(tl.int64) * row_bytes
    k32 = tl.arange(0, 32)
    gu32 = wg_ptr.to(tl.pointer_type(tl.uint32))
    gu8 = wg_ptr.to(tl.pointer_type(tl.uint8))
    uu32 = wu_ptr.to(tl.pointer_type(tl.uint32))
    uu8 = wu_ptr.to(tl.pointer_type(tl.uint8))
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k_blk in tl.range(0, K // 256):
        base = row_offs + (k_blk * 144).to(tl.int64)
        h_idx = base // 4
        gh0, gh1, gh2, gh3 = tl.load(gu32 + h_idx), tl.load(gu32 + h_idx + 1), tl.load(gu32 + h_idx + 2), tl.load(gu32 + h_idx + 3)
        gd = (gh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        gdm = (gh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        uh0, uh1, uh2, uh3 = tl.load(uu32 + h_idx), tl.load(uu32 + h_idx + 1), tl.load(uu32 + h_idx + 2), tl.load(uu32 + h_idx + 3)
        ud = (uh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        udm = (uh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        for sub_pair in tl.static_range(4):
            shift_pair = (sub_pair % 2) * 16
            k_base = k_blk * 256 + sub_pair * 64
            a_lo = tl.load(a_ptr + rm[:, None] * K + (k_base + k32)[None, :], mask=m_mask[:, None], other=0.0)
            a_hi = tl.load(a_ptr + rm[:, None] * K + (k_base + 32 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            s0p, s1p, s2p = gh1 >> shift_pair, gh2 >> shift_pair, gh3 >> shift_pair
            s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
            s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
            if sub_pair < 2:
                sc_e, mn_e, sc_o, mn_o = (s0e & 0x3F).to(tl.float32), (s1e & 0x3F).to(tl.float32), (s0o & 0x3F).to(tl.float32), (s1o & 0x3F).to(tl.float32)
            else:
                sc_e, mn_e = ((s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32), ((s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
                sc_o, mn_o = ((s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32), ((s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
            qb = tl.load(gu8 + base[:, None] + 16 + sub_pair * 32 + k32[None, :])
            acc_g = tl.dot(a_lo, tl.trans((qb & 0x0F).to(tl.float16) * (gd * sc_e).to(tl.float16)[:, None] - (gdm * mn_e).to(tl.float16)[:, None]), acc_g)
            acc_g = tl.dot(a_hi, tl.trans(((qb >> 4) & 0x0F).to(tl.float16) * (gd * sc_o).to(tl.float16)[:, None] - (gdm * mn_o).to(tl.float16)[:, None]), acc_g)
            s0p, s1p, s2p = uh1 >> shift_pair, uh2 >> shift_pair, uh3 >> shift_pair
            s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
            s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
            if sub_pair < 2:
                sc_e, mn_e, sc_o, mn_o = (s0e & 0x3F).to(tl.float32), (s1e & 0x3F).to(tl.float32), (s0o & 0x3F).to(tl.float32), (s1o & 0x3F).to(tl.float32)
            else:
                sc_e, mn_e = ((s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32), ((s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
                sc_o, mn_o = ((s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32), ((s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
            qb = tl.load(uu8 + base[:, None] + 16 + sub_pair * 32 + k32[None, :])
            acc_u = tl.dot(a_lo, tl.trans((qb & 0x0F).to(tl.float16) * (ud * sc_e).to(tl.float16)[:, None] - (udm * mn_e).to(tl.float16)[:, None]), acc_u)
            acc_u = tl.dot(a_hi, tl.trans(((qb >> 4) & 0x0F).to(tl.float16) * (ud * sc_o).to(tl.float16)[:, None] - (udm * mn_o).to(tl.float16)[:, None]), acc_u)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _q6_k_wmma_gemm_kernel(
    a_ptr, w_ptr, c_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Fast u8 Q6_K + packed FP16 dequant + FP16 WMMA GEMM (MALL-cached)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < M
    row_bytes: tl.constexpr = (K // 256) * 210
    row_offs = rn.to(tl.int64) * row_bytes
    u8 = w_ptr.to(tl.pointer_type(tl.uint8))
    i8 = w_ptr.to(tl.pointer_type(tl.int8))
    f16 = w_ptr.to(tl.pointer_type(tl.float16))
    k32 = tl.arange(0, 32)
    sc_half = k32 // 16
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_blk in tl.range(0, K // 256):
        base = row_offs + (k_blk * 210).to(tl.int64)
        d = tl.load(f16 + (base // 2) + 104).to(tl.float32)
        for half in tl.static_range(2):
            ql0 = tl.load(u8 + base[:, None] + half * 64 + k32[None, :])
            qh = tl.load(u8 + base[:, None] + 128 + half * 32 + k32[None, :])
            k_base = k_blk * 256 + half * 128
            sc_base = base[:, None] + 192 + half * 8 + sc_half[None, :]
            s0 = (tl.load(i8 + sc_base).to(tl.float32) * d[:, None]).to(tl.float16)
            w = (((ql0 & 0x0F) | ((qh & 0x03) << 4)).to(tl.float16) - 32.0) * s0
            a = tl.load(a_ptr + rm[:, None] * K + (k_base + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
            s2 = (tl.load(i8 + sc_base + 4).to(tl.float32) * d[:, None]).to(tl.float16)
            w = ((((ql0 >> 4) & 0x0F) | (((qh >> 4) & 0x03) << 4)).to(tl.float16) - 32.0) * s2
            a = tl.load(a_ptr + rm[:, None] * K + (k_base + 64 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
            ql1 = tl.load(u8 + base[:, None] + half * 64 + 32 + k32[None, :])
            s1 = (tl.load(i8 + sc_base + 2).to(tl.float32) * d[:, None]).to(tl.float16)
            w = (((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)).to(tl.float16) - 32.0) * s1
            a = tl.load(a_ptr + rm[:, None] * K + (k_base + 32 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
            s3 = (tl.load(i8 + sc_base + 6).to(tl.float32) * d[:, None]).to(tl.float16)
            w = ((((ql1 >> 4) & 0x0F) | (((qh >> 6) & 0x03) << 4)).to(tl.float16) - 32.0) * s3
            a = tl.load(a_ptr + rm[:, None] * K + (k_base + 96 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc, mask=m_mask[:, None])


@triton.jit
def _q6_k_gemv_1tok_kernel(x_ptr, w_ptr, out_ptr, N, K: tl.constexpr):
    """Fast 1-token Q6_K GEMV for lm_head (4 rows per CTA, K=2048)."""
    pid = tl.program_id(0)
    r = pid * 4 + tl.arange(0, 4)
    rmask = r < N
    row_bytes: tl.constexpr = (K // 256) * 210
    row_offs = tl.where(rmask, r, 0).to(tl.int64) * row_bytes
    u8 = w_ptr.to(tl.pointer_type(tl.uint8))
    i8 = w_ptr.to(tl.pointer_type(tl.int8))
    f16 = w_ptr.to(tl.pointer_type(tl.float16))
    k32 = tl.arange(0, 32)
    acc = tl.zeros((4, 32), dtype=tl.float32)
    for k_blk in tl.range(0, K // 256):
        base = row_offs + (k_blk * 210).to(tl.int64)
        d = tl.load(f16 + ((base + 208) // 2).to(tl.int64), cache_modifier=".cg").to(tl.float32)
        for half in tl.static_range(2):
            ql0 = tl.load(u8 + base[:, None] + half * 64 + k32[None, :], cache_modifier=".cg")
            ql1 = tl.load(u8 + base[:, None] + half * 64 + 32 + k32[None, :], cache_modifier=".cg")
            qh = tl.load(u8 + base[:, None] + 128 + half * 32 + k32[None, :], cache_modifier=".cg")
            sc_idx = half * 8 + (k32 // 16)
            s0 = tl.load(i8 + base[:, None] + 192 + sc_idx[None, :], cache_modifier=".cg").to(tl.float32) * d[:, None]
            s1 = tl.load(i8 + base[:, None] + 192 + sc_idx[None, :] + 2, cache_modifier=".cg").to(tl.float32) * d[:, None]
            s2 = tl.load(i8 + base[:, None] + 192 + sc_idx[None, :] + 4, cache_modifier=".cg").to(tl.float32) * d[:, None]
            s3 = tl.load(i8 + base[:, None] + 192 + sc_idx[None, :] + 6, cache_modifier=".cg").to(tl.float32) * d[:, None]
            k_base = k_blk * 256 + half * 128
            x0 = tl.load(x_ptr + k_base + k32)[None, :]
            x1 = tl.load(x_ptr + k_base + 32 + k32)[None, :]
            x2 = tl.load(x_ptr + k_base + 64 + k32)[None, :]
            x3 = tl.load(x_ptr + k_base + 96 + k32)[None, :]
            acc += ((((ql0 & 0x0F) | ((qh & 0x03) << 4)).to(tl.int32) - 32).to(tl.float32) * s0) * x0
            acc += ((((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)).to(tl.int32) - 32).to(tl.float32) * s1) * x1
            acc += (((((ql0 >> 4) & 0x0F) | (((qh >> 4) & 0x03) << 4)).to(tl.int32) - 32).to(tl.float32) * s2) * x2
            acc += (((((ql1 >> 4) & 0x0F) | (((qh >> 6) & 0x03) << 4)).to(tl.int32) - 32).to(tl.float32) * s3) * x3
    tl.store(out_ptr + r, tl.sum(acc, axis=1), mask=rmask)


@triton.jit
def _moe_gate_up_q4k_kernel(
    a_ptr, w_gate_ptr, w_up_ptr, out_ptr,
    sorted_tok_ptr, tile_exp_ptr, tile_off_ptr, tile_len_ptr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Fallback Triton u8 + FP16 packed dequant Token-Grouped Q4_K gate + up + silu."""
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    exp = tl.load(tile_exp_ptr + pid_t).to(tl.int64)
    t_off = tl.load(tile_off_ptr + pid_t)
    t_len = tl.load(tile_len_ptr + pid_t)
    m_loc = tl.arange(0, BM)
    m_mask = m_loc < t_len
    tok_ids = tl.load(sorted_tok_ptr + t_off + m_loc, mask=m_mask, other=0).to(tl.int64)
    rn = pid_n * BN + tl.arange(0, BN)
    row_bytes: tl.constexpr = (K // 256) * 144
    exp_off = exp * N * row_bytes + rn.to(tl.int64) * row_bytes
    k32 = tl.arange(0, 32)
    gu32 = w_gate_ptr.to(tl.pointer_type(tl.uint32))
    gu8 = w_gate_ptr.to(tl.pointer_type(tl.uint8))
    uu32 = w_up_ptr.to(tl.pointer_type(tl.uint32))
    uu8 = w_up_ptr.to(tl.pointer_type(tl.uint8))
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k_blk in tl.range(0, K // 256):
        base = exp_off + (k_blk * 144).to(tl.int64)
        h_idx = base // 4
        gh0, gh1, gh2, gh3 = tl.load(gu32 + h_idx), tl.load(gu32 + h_idx + 1), tl.load(gu32 + h_idx + 2), tl.load(gu32 + h_idx + 3)
        gd = (gh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        gdm = (gh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        uh0, uh1, uh2, uh3 = tl.load(uu32 + h_idx), tl.load(uu32 + h_idx + 1), tl.load(uu32 + h_idx + 2), tl.load(uu32 + h_idx + 3)
        ud = (uh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        udm = (uh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        for sub_pair in tl.static_range(4):
            shift_pair = (sub_pair % 2) * 16
            k_base = k_blk * 256 + sub_pair * 64
            a_lo = tl.load(a_ptr + tok_ids[:, None] * K + (k_base + k32)[None, :], mask=m_mask[:, None], other=0.0)
            a_hi = tl.load(a_ptr + tok_ids[:, None] * K + (k_base + 32 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            s0p, s1p, s2p = gh1 >> shift_pair, gh2 >> shift_pair, gh3 >> shift_pair
            s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
            s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
            if sub_pair < 2:
                sc_e, mn_e, sc_o, mn_o = (s0e & 0x3F).to(tl.float32), (s1e & 0x3F).to(tl.float32), (s0o & 0x3F).to(tl.float32), (s1o & 0x3F).to(tl.float32)
            else:
                sc_e, mn_e = ((s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32), ((s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
                sc_o, mn_o = ((s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32), ((s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
            qb = tl.load(gu8 + base[:, None] + 16 + sub_pair * 32 + k32[None, :])
            acc_g = tl.dot(a_lo, tl.trans((qb & 0x0F).to(tl.float16) * (gd * sc_e).to(tl.float16)[:, None] - (gdm * mn_e).to(tl.float16)[:, None]), acc_g)
            acc_g = tl.dot(a_hi, tl.trans(((qb >> 4) & 0x0F).to(tl.float16) * (gd * sc_o).to(tl.float16)[:, None] - (gdm * mn_o).to(tl.float16)[:, None]), acc_g)
            s0p, s1p, s2p = uh1 >> shift_pair, uh2 >> shift_pair, uh3 >> shift_pair
            s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
            s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
            if sub_pair < 2:
                sc_e, mn_e, sc_o, mn_o = (s0e & 0x3F).to(tl.float32), (s1e & 0x3F).to(tl.float32), (s0o & 0x3F).to(tl.float32), (s1o & 0x3F).to(tl.float32)
            else:
                sc_e, mn_e = ((s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32), ((s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
                sc_o, mn_o = ((s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32), ((s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
            qb = tl.load(uu8 + base[:, None] + 16 + sub_pair * 32 + k32[None, :])
            acc_u = tl.dot(a_lo, tl.trans((qb & 0x0F).to(tl.float16) * (ud * sc_e).to(tl.float16)[:, None] - (udm * mn_e).to(tl.float16)[:, None]), acc_u)
            acc_u = tl.dot(a_hi, tl.trans(((qb >> 4) & 0x0F).to(tl.float16) * (ud * sc_o).to(tl.float16)[:, None] - (udm * mn_o).to(tl.float16)[:, None]), acc_u)
    tl.store(out_ptr + (t_off + m_loc)[:, None] * N + rn[None, :], (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _moe_down_q4k_seq_kernel(
    a_ptr, w_ptr, out_ptr, sorted_w_ptr, tile_exp_ptr, tile_off_ptr, tile_len_ptr,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Fallback Triton u8 Q4_K MoE down."""
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    exp = tl.load(tile_exp_ptr + pid_t).to(tl.int64)
    t_off = tl.load(tile_off_ptr + pid_t)
    t_len = tl.load(tile_len_ptr + pid_t)
    m_loc = tl.arange(0, BM)
    m_mask = m_loc < t_len
    rw = tl.load(sorted_w_ptr + t_off + m_loc, mask=m_mask, other=0.0)
    rn = pid_n * BN + tl.arange(0, BN)
    row_bytes: tl.constexpr = (K // 256) * 144
    exp_off = exp * N * row_bytes + rn.to(tl.int64) * row_bytes
    k32 = tl.arange(0, 32)
    u32 = w_ptr.to(tl.pointer_type(tl.uint32))
    u8 = w_ptr.to(tl.pointer_type(tl.uint8))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_blk in tl.range(0, K // 256):
        base = exp_off + (k_blk * 144).to(tl.int64)
        h_idx = base // 4
        h0, h1, h2, h3 = tl.load(u32 + h_idx), tl.load(u32 + h_idx + 1), tl.load(u32 + h_idx + 2), tl.load(u32 + h_idx + 3)
        d = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        dmin = (h0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        for sub_pair in tl.static_range(4):
            shift_pair = (sub_pair % 2) * 16
            s0p, s1p, s2p = h1 >> shift_pair, h2 >> shift_pair, h3 >> shift_pair
            s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
            s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
            if sub_pair < 2:
                sc_e, mn_e, sc_o, mn_o = (s0e & 0x3F).to(tl.float32), (s1e & 0x3F).to(tl.float32), (s0o & 0x3F).to(tl.float32), (s1o & 0x3F).to(tl.float32)
            else:
                sc_e, mn_e = ((s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32), ((s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
                sc_o, mn_o = ((s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32), ((s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
            qb = tl.load(u8 + base[:, None] + 16 + sub_pair * 32 + k32[None, :])
            k_base = k_blk * 256 + sub_pair * 64
            a_lo = tl.load(a_ptr + (t_off + m_loc)[:, None] * K + (k_base + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a_lo, tl.trans((qb & 0x0F).to(tl.float16) * (d * sc_e).to(tl.float16)[:, None] - (dmin * mn_e).to(tl.float16)[:, None]), acc)
            a_hi = tl.load(a_ptr + (t_off + m_loc)[:, None] * K + (k_base + 32 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a_hi, tl.trans(((qb >> 4) & 0x0F).to(tl.float16) * (d * sc_o).to(tl.float16)[:, None] - (dmin * mn_o).to(tl.float16)[:, None]), acc)
    tl.store(out_ptr + (t_off + m_loc)[:, None] * N + rn[None, :], (acc * rw[:, None]).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _moe_down_q6k_seq_kernel(
    a_ptr, w_ptr, out_ptr, sorted_w_ptr, tile_exp_ptr, tile_off_ptr, tile_len_ptr,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    """Fallback Triton u16 Q6_K MoE down."""
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    exp = tl.load(tile_exp_ptr + pid_t).to(tl.int64)
    t_off = tl.load(tile_off_ptr + pid_t)
    t_len = tl.load(tile_len_ptr + pid_t)
    m_loc = tl.arange(0, BM)
    m_mask = m_loc < t_len
    rw = tl.load(sorted_w_ptr + t_off + m_loc, mask=m_mask, other=0.0)
    rn = pid_n * BN + tl.arange(0, BN)
    row_bytes: tl.constexpr = (K // 256) * 210
    exp_off = exp * N * row_bytes + rn.to(tl.int64) * row_bytes
    u16 = w_ptr.to(tl.pointer_type(tl.uint16))
    i8 = w_ptr.to(tl.pointer_type(tl.int8))
    f16 = w_ptr.to(tl.pointer_type(tl.float16))
    k16 = tl.arange(0, 16)
    k32 = tl.arange(0, 32)
    sh16 = (tl.arange(0, 2) * 8)[None, None, :]
    sc_half = k32 // 16
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_blk in tl.range(0, K // 256):
        base = exp_off + (k_blk * 210).to(tl.int64)
        base16 = base // 2
        d = tl.load(f16 + base16 + 104).to(tl.float32)
        for half in tl.static_range(2):
            ql0_16 = tl.load(u16 + base16[:, None] + half * 32 + k16[None, :]).to(tl.uint32)
            ql0 = tl.reshape((ql0_16[:, :, None] >> sh16) & 0xFF, (BN, 32))
            qh_16 = tl.load(u16 + base16[:, None] + 64 + half * 16 + k16[None, :]).to(tl.uint32)
            qh = tl.reshape((qh_16[:, :, None] >> sh16) & 0xFF, (BN, 32))
            k_base = k_blk * 256 + half * 128
            sc_base = base[:, None] + 192 + half * 8 + sc_half[None, :]
            s0 = (tl.load(i8 + sc_base).to(tl.float32) * d[:, None]).to(tl.float16)
            w = (((ql0 & 0x0F) | ((qh & 0x03) << 4)).to(tl.float16) - 32.0) * s0
            a = tl.load(a_ptr + (t_off + m_loc)[:, None] * K + (k_base + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
            s2 = (tl.load(i8 + sc_base + 4).to(tl.float32) * d[:, None]).to(tl.float16)
            w = ((((ql0 >> 4) & 0x0F) | (((qh >> 4) & 0x03) << 4)).to(tl.float16) - 32.0) * s2
            a = tl.load(a_ptr + (t_off + m_loc)[:, None] * K + (k_base + 64 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
            ql1_16 = tl.load(u16 + base16[:, None] + half * 32 + 16 + k16[None, :]).to(tl.uint32)
            ql1 = tl.reshape((ql1_16[:, :, None] >> sh16) & 0xFF, (BN, 32))
            s1 = (tl.load(i8 + sc_base + 2).to(tl.float32) * d[:, None]).to(tl.float16)
            w = (((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)).to(tl.float16) - 32.0) * s1
            a = tl.load(a_ptr + (t_off + m_loc)[:, None] * K + (k_base + 32 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
            s3 = (tl.load(i8 + sc_base + 6).to(tl.float32) * d[:, None]).to(tl.float16)
            w = ((((ql1 >> 4) & 0x0F) | (((qh >> 6) & 0x03) << 4)).to(tl.float16) - 32.0) * s3
            a = tl.load(a_ptr + (t_off + m_loc)[:, None] * K + (k_base + 96 + k32)[None, :], mask=m_mask[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(w), acc)
    tl.store(out_ptr + (t_off + m_loc)[:, None] * N + rn[None, :], (acc * rw[:, None]).to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _moe_gather_sum8_shared_kernel(down_sorted_ptr, inv_order_ptr, sh_down_ptr, sg_ptr, out_ptr, T, N: tl.constexpr):
    """Gather-sum 8 expert routes + add shared_down * sg in 1 pass, grid=(8, T)."""
    col_blk = tl.program_id(0)
    tid = tl.program_id(1)
    c = col_blk * 256 + tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    for rt in tl.static_range(8):
        pos = tl.load(inv_order_ptr + tid * 8 + rt).to(tl.int64)
        acc += tl.load(down_sorted_ptr + pos * N + c).to(tl.float32)
    sg = tl.load(sg_ptr + tid)
    sh = tl.load(sh_down_ptr + tid.to(tl.int64) * N + c)
    tl.store(out_ptr + tid.to(tl.int64) * N + c, acc + sh * sg)


@triton.jit
def _gdn_conv1d_silu_qknorm_kernel(
    qkvz_ptr, conv_state_ptr, cw_ptr,
    q_ptr, k_ptr, v_ptr,
    T,
):
    """Fused 4-tap conv1d + silu + Q/K L2-norm reading conv_state[1024, 3, 8] directly, grid=(64, T)."""
    head = tl.program_id(0)
    tid = tl.program_id(1)
    d = tl.arange(0, 128)
    ch = head * 128 + d
    cs_grp = (ch // 8) * 24 + (ch % 8)  # [1024, 3, 8] flat offset for tap 0
    w0 = tl.load(cw_ptr + ch * 4 + 0)
    w1 = tl.load(cw_ptr + ch * 4 + 1)
    w2 = tl.load(cw_ptr + ch * 4 + 2)
    w3 = tl.load(cw_ptr + ch * 4 + 3)

    x3 = tl.load(qkvz_ptr + tid.to(tl.int64) * 12288 + ch)
    if tid >= 1:
        x2 = tl.load(qkvz_ptr + (tid - 1).to(tl.int64) * 12288 + ch)
    else:
        x2 = tl.load(conv_state_ptr + cs_grp + 2 * 8)
    if tid >= 2:
        x1 = tl.load(qkvz_ptr + (tid - 2).to(tl.int64) * 12288 + ch)
    else:
        x1 = tl.load(conv_state_ptr + cs_grp + (1 + tid) * 8)
    if tid >= 3:
        x0 = tl.load(qkvz_ptr + (tid - 3).to(tl.int64) * 12288 + ch)
    else:
        x0 = tl.load(conv_state_ptr + cs_grp + tid * 8)

    y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
    y = y * tl.sigmoid(y)
    if head < 16:
        inv_l2 = tl.rsqrt(tl.sum(y * y, axis=0) + 1e-6) * 0.08838834764831845
        tl.store(q_ptr + (tid.to(tl.int64) * 16 + head) * 128 + d, y * inv_l2)
    elif head < 32:
        inv_l2 = tl.rsqrt(tl.sum(y * y, axis=0) + 1e-6)
        tl.store(k_ptr + (tid.to(tl.int64) * 16 + (head - 16)) * 128 + d, y * inv_l2)
    else:
        tl.store(v_ptr + (tid.to(tl.int64) * 32 + (head - 32)) * 128 + d, y)


@triton.jit
def _gdn_update_conv_state_kernel(qkvz_ptr, conv_state_ptr, T):
    """Update conv_state[1024, 3, 8] from last 3 tokens of qkvz (when T >= 3), grid=(64,)."""
    head = tl.program_id(0)
    d = tl.arange(0, 128)
    ch = head * 128 + d
    cs_grp = (ch // 8) * 24 + (ch % 8)
    for tap in tl.static_range(3):
        val = tl.load(qkvz_ptr + (T - 3 + tap).to(tl.int64) * 12288 + ch)
        tl.store(conv_state_ptr + cs_grp + tap * 8, val)


@triton.jit
def _gdn_beta_g_kernel(b_raw_ptr, a_raw_ptr, alog_ptr, dtb_ptr, beta_ptr, g_ptr, T):
    """Fused beta = sigmoid(b_raw) and g = -exp(A_log) * softplus(a_raw + dt_bias), grid=(cdiv(T, 32),)."""
    pid = tl.program_id(0)
    rm = pid * 32 + tl.arange(0, 32)
    h = tl.arange(0, 32)
    m_mask = rm < T
    off = rm[:, None].to(tl.int64) * 32 + h[None, :]
    b = tl.load(b_raw_ptr + off, mask=m_mask[:, None], other=0.0).to(tl.float32)
    a = tl.load(a_raw_ptr + off, mask=m_mask[:, None], other=0.0).to(tl.float32)
    alog = tl.load(alog_ptr + h)[None, :]
    dtb = tl.load(dtb_ptr + h)[None, :]
    x = a + dtb
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    tl.store(beta_ptr + off, tl.sigmoid(b), mask=m_mask[:, None])
    tl.store(g_ptr + off, -tl.exp(alog) * sp, mask=m_mask[:, None])


@triton.jit
def _gdn_out_norm_gate_kernel(core_ptr, qkvz_ptr, norm_w_ptr, out_f16_ptr, T):
    """Fused GDN RMSNorm(core_out) * attn_norm * sigmoid(z) -> fp16, grid=(32, T)."""
    h = tl.program_id(0)
    tid = tl.program_id(1)
    d = tl.arange(0, 128)
    x = tl.load(core_ptr + (tid.to(tl.int64) * 32 + h) * 128 + d)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 128.0) + 1e-6)
    w = tl.load(norm_w_ptr + d)
    z = tl.load(qkvz_ptr + tid.to(tl.int64) * 12288 + 8192 + h * 128 + d)
    y = x * inv_rms * w * tl.sigmoid(z)
    tl.store(out_f16_ptr + (tid.to(tl.int64) * 32 + h) * 128 + d, y.to(tl.float16))


@triton.jit
def _gdn_wy_fsub_c32_kernel(
    k_ptr, v_ptr, beta_ptr, g_ptr,
    W_ptr, U_ptr, gcum_ptr, gl_exp_ptr,
    T, NC, STRIDE_H,
):
    """Stage 1: Exact C=32 forward-sub WY prep (BF16, zero-copy stride_h=NC_max)."""
    C: tl.constexpr = 32
    h = tl.program_id(0)
    c = tl.program_id(1)
    kh = h % 16
    r = tl.arange(0, C)
    d = tl.arange(0, 128)
    t_idx = c * C + r
    valid = t_idx < T
    k_c = tl.load(k_ptr + (t_idx[:, None].to(tl.int64) * 16 + kh) * 128 + d[None, :], mask=valid[:, None], other=0.0)
    v_c = tl.load(v_ptr + (t_idx[:, None].to(tl.int64) * 32 + h) * 128 + d[None, :], mask=valid[:, None], other=0.0)
    b_c = tl.load(beta_ptr + t_idx.to(tl.int64) * 32 + h, mask=valid, other=0.0)
    g_c = tl.load(g_ptr + t_idx.to(tl.int64) * 32 + h, mask=valid, other=0.0)
    g_cum = tl.cumsum(g_c, axis=0)
    hc_idx = h.to(tl.int64) * STRIDE_H + c
    tl.store(gcum_ptr + hc_idx * C + r, g_cum)
    c_last = tl.minimum(C - 1, T - c * C - 1)
    g_last = tl.sum(tl.where(r == c_last, g_cum, 0.0), axis=0)
    tl.store(gl_exp_ptr + hc_idx, tl.exp(g_last))

    k_bf = k_c.to(tl.bfloat16)
    kk = tl.dot(k_bf, tl.trans(k_bf))
    strict_lo = r[:, None] > r[None, :]
    A = tl.where(strict_lo, b_c[:, None] * tl.exp(tl.where(strict_lo, g_cum[:, None] - g_cum[None, :], -1e9)) * kk, 0.0)

    inv = (r[:, None] == r[None, :]).to(tl.float32)
    for i in tl.range(1, C):
        row_a = tl.sum(tl.where(r[:, None] == i, A, 0.0), axis=0)
        new_row = -tl.sum(row_a[:, None] * inv, axis=0)
        inv = tl.where(r[:, None] == i, new_row[None, :] + (r[None, :] == i).to(tl.float32), inv)

    inv_bf = inv.to(tl.bfloat16)
    W_c = tl.dot(inv_bf, ((b_c * tl.exp(g_cum))[:, None] * k_c).to(tl.bfloat16))
    U_c = tl.dot(inv_bf, (b_c[:, None] * v_c).to(tl.bfloat16))
    out_base = hc_idx * C * 128 + r[:, None] * 128 + d[None, :]
    tl.store(W_ptr + out_base, W_c.to(tl.bfloat16))
    tl.store(U_ptr + out_base, U_c.to(tl.bfloat16))


@triton.jit
def _gdn_wy_qk_kscl_c32_kernel(
    q_ptr, k_ptr, gcum_ptr,
    Q_dec_ptr, K_scl_ptr, QK_ptr,
    T, NC, STRIDE_H,
):
    """Stage 2: Precompute Q_dec, K_scl, and causal QK_dec (zero-copy stride_h=NC_max)."""
    C: tl.constexpr = 32
    h = tl.program_id(0)
    c = tl.program_id(1)
    kh = h % 16
    r = tl.arange(0, C)
    d = tl.arange(0, 128)
    t_idx = c * C + r
    valid = t_idx < T
    hc_idx = h.to(tl.int64) * STRIDE_H + c
    g_cum = tl.load(gcum_ptr + hc_idx * C + r)
    c_last = tl.minimum(C - 1, T - c * C - 1)
    g_last = tl.load(gcum_ptr + hc_idx * C + c_last)
    q_c = tl.load(q_ptr + (t_idx[:, None].to(tl.int64) * 16 + kh) * 128 + d[None, :], mask=valid[:, None], other=0.0)
    k_c = tl.load(k_ptr + (t_idx[:, None].to(tl.int64) * 16 + kh) * 128 + d[None, :], mask=valid[:, None], other=0.0)
    out_base = hc_idx * C * 128 + r[:, None] * 128 + d[None, :]
    tl.store(Q_dec_ptr + out_base, (q_c * tl.exp(g_cum)[:, None]).to(tl.bfloat16))
    k_scale = tl.where(valid, tl.exp(tl.where(valid, g_last - g_cum, -1e9)), 0.0)
    tl.store(K_scl_ptr + out_base, (k_c * k_scale[:, None]).to(tl.bfloat16))
    lo_incl = r[:, None] >= r[None, :]
    qk = tl.dot(q_c.to(tl.bfloat16), tl.trans(k_c.to(tl.bfloat16)))
    qk_dec = tl.where(lo_incl, qk * tl.exp(tl.where(lo_incl, g_cum[:, None] - g_cum[None, :], -1e9)), 0.0)
    tl.store(QK_ptr + hc_idx * C * C + r[:, None] * C + r[None, :], qk_dec.to(tl.bfloat16))


@triton.jit
def _gdn_wy_recurrence_c32_kernel(
    W_ptr, U_ptr, Q_dec_ptr, K_scl_ptr, QK_ptr, gl_exp_ptr, state_ptr, out_ptr,
    T, NC, STRIDE_H, BV: tl.constexpr,
):
    """Stage 3: Ultra-fast C=32 BF16 WY recurrence (0.16 ms @ T=512, 0.37 ms @ T=1024)."""
    C: tl.constexpr = 32
    h = tl.program_id(0)
    vb = tl.program_id(1)
    r = tl.arange(0, C)
    v_offs = vb * BV + tl.arange(0, BV)
    k_offs = tl.arange(0, 128)
    s_base = h.to(tl.int64) * 16384 + v_offs[:, None].to(tl.int64) * 128 + k_offs[None, :]
    S = tl.load(state_ptr + s_base)
    for c in tl.range(0, NC, num_stages=1):
        t_idx = c * C + r
        valid = t_idx < T
        hc_idx = h.to(tl.int64) * STRIDE_H + c
        base_ck = hc_idx * C * 128
        W_c = tl.load(W_ptr + base_ck + r[:, None] * 128 + k_offs[None, :])
        U_c = tl.load(U_ptr + base_ck + r[:, None] * 128 + v_offs[None, :]).to(tl.float32)
        S_bf = S.to(tl.bfloat16)
        v_new = (U_c - tl.dot(W_c, tl.trans(S_bf))).to(tl.bfloat16)
        Q_c = tl.load(Q_dec_ptr + base_ck + r[:, None] * 128 + k_offs[None, :])
        QK_c = tl.load(QK_ptr + hc_idx * C * C + r[:, None] * C + r[None, :])
        o_c = tl.dot(Q_c, tl.trans(S_bf)) + tl.dot(QK_c, v_new)
        tl.store(out_ptr + (t_idx[:, None].to(tl.int64) * 32 + h) * 128 + v_offs[None, :], o_c, mask=valid[:, None])
        K_c = tl.load(K_scl_ptr + base_ck + r[:, None] * 128 + k_offs[None, :])
        gl_e = tl.load(gl_exp_ptr + hc_idx)
        S = S * gl_e + tl.dot(tl.trans(v_new), K_c)
    tl.store(state_ptr + s_base, S)


@triton.jit
def _gdn_serial_short_kernel(
    q_ptr, k_ptr, v_ptr, beta_ptr, g_ptr, state_ptr, out_ptr,
    T, BV: tl.constexpr,
):
    """Exact FP32 serial recurrence for tiny prompts (T <= 32)."""
    h = tl.program_id(0)
    vb = tl.program_id(1)
    kh = h % 16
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


@triton.jit
def _qsa_norm_rope_f16_kernel(
    x_ptr, w_ptr, inv_freq_ptr, out_f16_ptr,
    T, pos0,
    NH: tl.constexpr, STRIDE_H: tl.constexpr,
):
    """Fused RMSNorm + partial RoPE (first 64 of 256 dims) -> fp16, grid=(NH, T)."""
    h = tl.program_id(0)
    tid = tl.program_id(1)
    d = tl.arange(0, 256)
    base_in = tid.to(tl.int64) * (NH * STRIDE_H) + h * STRIDE_H
    x = tl.load(x_ptr + base_in + d)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 256.0) + 1e-6)
    w = tl.load(w_ptr + d)
    y = x * inv_rms * w
    base_out = (tid.to(tl.int64) * NH + h) * 256
    tl.store(out_f16_ptr + base_out + d, y.to(tl.float16))
    r = tl.arange(0, 32)
    x1 = tl.load(x_ptr + base_in + r) * inv_rms * tl.load(w_ptr + r)
    x2 = tl.load(x_ptr + base_in + 32 + r) * inv_rms * tl.load(w_ptr + 32 + r)
    ang = (pos0 + tid).to(tl.float32) * tl.load(inv_freq_ptr + r)
    cs = tl.cos(ang)
    sn = tl.sin(ang)
    tl.store(out_f16_ptr + base_out + r, (x1 * cs - x2 * sn).to(tl.float16))
    tl.store(out_f16_ptr + base_out + 32 + r, (x2 * cs + x1 * sn).to(tl.float16))


@triton.jit
def _qsa_out_gate_f16_kernel(out_ptr, qg_ptr, gated_f16_ptr, T):
    """Fused QSA out * sigmoid(gate) -> fp16, grid=(16, T)."""
    h = tl.program_id(0)
    tid = tl.program_id(1)
    d = tl.arange(0, 256)
    o = tl.load(out_ptr + (tid.to(tl.int64) * 16 + h) * 256 + d)
    g = tl.load(qg_ptr + (tid.to(tl.int64) * 32 + h * 2 + 1) * 256 + d)
    tl.store(gated_f16_ptr + (tid.to(tl.int64) * 16 + h) * 256 + d, (o * tl.sigmoid(g)).to(tl.float16))


@triton.jit
def _qsa_flash_attn_causal_kernel(
    q_ptr, kv_caches_ptr, bt_ptr, out_ptr,
    T, pos0, KV_LEN, lid,
    scale: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Causal WMMA FlashAttention reading paged KV directly (zero contiguous copy!), grid=(16, n_qblocks)."""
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
        pblk = tl.load(bt_ptr + (k_start // 256)).to(tl.int64)
        boff = (k_start % 256) + rn0
        blk_lid_base = (pblk * 10 + lid) * 262144
        k_base = blk_lid_base + boff[:, None].to(tl.int64) * 512 + hkv * 256
        v_base = blk_lid_base + 131072 + boff[:, None].to(tl.int64) * 512 + hkv * 256
        k0 = tl.load(kv_caches_ptr + k_base + d0[None, :], mask=k_mask[:, None], other=0.0)
        k1 = tl.load(kv_caches_ptr + k_base + d1[None, :], mask=k_mask[:, None], other=0.0)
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
        v0 = tl.load(kv_caches_ptr + v_base + d0[None, :], mask=k_mask[:, None], other=0.0)
        v1 = tl.load(kv_caches_ptr + v_base + d1[None, :], mask=k_mask[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_f16, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_f16, v1)
    inv_l = 1.0 / tl.maximum(l_i, 1e-20)
    tl.store(out_ptr + q_base + d0[None, :], acc0 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(out_ptr + q_base + d1[None, :], acc1 * inv_l[:, None], mask=m_mask[:, None])


@triton.jit
def _qsa_flash_attn_sparse_kernel(
    q_ptr, kv_caches_ptr, bt_ptr, idx_ptr, out_ptr,
    T, pos0, KV_LEN, lid, n_groups_sel,
    scale: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Causal sparse QSA WMMA FlashAttention reading paged KV directly, grid=(16, n_qblocks)."""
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
    n_toks = n_groups_sel * 4
    rn0 = tl.arange(0, BN)
    for t_start in tl.range(0, n_toks, BN):
        slot = t_start + rn0
        s_mask = slot < n_toks
        grp = tl.load(idx_ptr + pid_m * n_groups_sel + (slot // 4), mask=s_mask, other=-1)
        tok = grp * 4 + (slot % 4)
        valid_tok = s_mask & (grp >= 0) & (tok < KV_LEN)
        safe_tok = tl.where(valid_tok, tok, 0)
        pblk = tl.load(bt_ptr + (safe_tok // 256)).to(tl.int64)
        boff = (safe_tok % 256).to(tl.int64)
        blk_lid_base = (pblk * 10 + lid) * 262144
        k_base = blk_lid_base[:, None] + boff[:, None] * 512 + hkv * 256
        v_base = blk_lid_base[:, None] + 131072 + boff[:, None] * 512 + hkv * 256
        k0 = tl.load(kv_caches_ptr + k_base + d0[None, :], mask=valid_tok[:, None], other=0.0)
        k1 = tl.load(kv_caches_ptr + k_base + d1[None, :], mask=valid_tok[:, None], other=0.0)
        sc = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * scale
        causal = valid_tok[None, :] & (tok[None, :] <= q_pos[:, None])
        sc = tl.where(causal, sc, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(sc, axis=1))
        o_m = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.where(l_i > 0.0, tl.exp2((m_i - o_m) * 1.4426950408889634), 0.0)
        p = tl.where(causal, tl.exp2((sc - o_m[:, None]) * 1.4426950408889634), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij
        p_f16 = p.to(tl.float16)
        v0 = tl.load(kv_caches_ptr + v_base + d0[None, :], mask=valid_tok[:, None], other=0.0)
        v1 = tl.load(kv_caches_ptr + v_base + d1[None, :], mask=valid_tok[:, None], other=0.0)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_f16, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_f16, v1)
    inv_l = 1.0 / tl.maximum(l_i, 1e-20)
    tl.store(out_ptr + q_base + d0[None, :], acc0 * inv_l[:, None], mask=m_mask[:, None])
    tl.store(out_ptr + q_base + d1[None, :], acc1 * inv_l[:, None], mask=m_mask[:, None])


# ---------------------------------------------------------------------------
# 2. Zero-Copy Weight Extractor & High-Throughput Prefill Engine
# ---------------------------------------------------------------------------

def _view_rdata(rdata: torch.Tensor, entry: dict) -> torch.Tensor:
    off = int(entry["offset"])
    nb = int(entry["nbytes"])
    raw = rdata[off:off + nb]
    dt = entry["dtype"]
    sh = list(entry["shape"])
    if isinstance(dt, dict):
        elem = dt["elem_type"]
        torch_dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[elem]
        total_elems = nb // torch.tensor([], dtype=torch_dt).element_size()
        return raw.view(torch_dt).view(total_elems)
    torch_dt = {
        "uint8": torch.uint8,
        "int32": torch.int32,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dt]
    return raw.view(torch_dt).view(*sh)


@dataclass
class _LayerWeights:
    layer_idx: int
    kind: str  # "linear" or "qsa"
    state_layer_id: int
    w: dict[str, torch.Tensor]


class AmdChunkedPrefillEngine:
    """Zero-copy RDNA3.5 WMMA chunked prefill engine attached to a loaded FlagMega runtime."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.device = torch.device(runtime._device)
        self._hip = _load_amd_wmma_hip_lib()
        self._ws_T = 0
        self._ws_NC = 0
        self._load_weights()

    def _ensure_workspace(self, T: int):
        if T <= self._ws_T:
            return
        dev = self.device
        # HC workspace (BF16-only, zero per-call allocs)
        self._ws_norm_bf16 = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
        self._ws_hc_down_260 = torch.empty((T, 260), dtype=torch.bfloat16, device=dev)
        self._ws_hc_down_256 = torch.empty((T, 256), dtype=torch.bfloat16, device=dev)
        self._ws_down_act = torch.empty((T, 256), dtype=torch.bfloat16, device=dev)
        self._ws_hc_up = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
        self._ws_inj = torch.empty((T, 4), dtype=torch.float32, device=dev)
        self._ws_mixed = torch.empty((T, 2048), dtype=torch.float32, device=dev)
        self._ws_mixed_f16 = torch.empty((T, 2048), dtype=torch.float16, device=dev)
        self._ws_mixed_bf16 = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
        # Q8_1 quantization workspace for native HIP INT8 WMMA
        self._ws_qi_2048 = torch.empty((T, 2048), dtype=torch.int8, device=dev)
        self._ws_asc_2048 = torch.empty((2048 // 32, T), dtype=torch.float32, device=dev)
        self._ws_asm_2048 = torch.empty((2048 // 16, T), dtype=torch.float32, device=dev)
        self._ws_mqi_512 = torch.empty((T * 8, 512), dtype=torch.int8, device=dev)
        self._ws_masc_512 = torch.empty((512 // 32, T * 8), dtype=torch.float32, device=dev)
        self._ws_masm_512 = torch.empty((512 // 16, T * 8), dtype=torch.float32, device=dev)
        # MoE workspace (zero-sync HIP routing + tiling buffers)
        max_tiles_cap = 256 + (T * 8) // 32 + 16
        self._ws_router_logits = torch.empty((T, 256), dtype=torch.float32, device=dev)
        self._ws_topk_ids = torch.empty((T * 8,), dtype=torch.int32, device=dev)
        self._ws_topk_w = torch.empty((T * 8,), dtype=torch.float32, device=dev)
        self._ws_exp_counts = torch.zeros((256,), dtype=torch.int32, device=dev)
        self._ws_write_cursor = torch.empty((256,), dtype=torch.int32, device=dev)
        self._ws_sorted_tok = torch.empty((T * 8,), dtype=torch.int32, device=dev)
        self._ws_sorted_w = torch.empty((T * 8,), dtype=torch.float32, device=dev)
        self._ws_inv_order = torch.empty((T * 8,), dtype=torch.int32, device=dev)
        self._ws_tile_exp = torch.empty((max_tiles_cap,), dtype=torch.int32, device=dev)
        self._ws_tile_off = torch.empty((max_tiles_cap,), dtype=torch.int32, device=dev)
        self._ws_tile_len = torch.empty((max_tiles_cap,), dtype=torch.int32, device=dev)
        self._ws_d_num_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
        self._ws_sg_raw = torch.empty((T, 1), dtype=torch.float32, device=dev)
        self._ws_moe_mid = torch.empty((T * 8, 512), dtype=torch.float16, device=dev)
        self._ws_moe_down = torch.empty((T * 8, 2048), dtype=torch.float16, device=dev)
        self._ws_moe_out = torch.empty((T, 2048), dtype=torch.float32, device=dev)
        self._ws_sh_mid = torch.empty((T, 512), dtype=torch.float16, device=dev)
        self._ws_sh_down = torch.empty((T, 2048), dtype=torch.float32, device=dev)
        self._ws_arange8 = torch.arange(T * 8, device=dev, dtype=torch.int32)
        # GDN workspace (stride_h = self._ws_NC -> ZERO .contiguous() copies ever!)
        NC = (T + 31) // 32
        self._ws_NC = NC
        self._ws_qkvz = torch.empty((T, 12288), dtype=torch.float32, device=dev)
        self._ws_gdn_q = torch.empty((T, 16, 128), dtype=torch.float32, device=dev)
        self._ws_gdn_k = torch.empty((T, 16, 128), dtype=torch.float32, device=dev)
        self._ws_gdn_v = torch.empty((T, 32, 128), dtype=torch.float32, device=dev)
        self._ws_gdn_beta = torch.empty((T, 32), dtype=torch.float32, device=dev)
        self._ws_gdn_g = torch.empty((T, 32), dtype=torch.float32, device=dev)
        self._ws_gdn_braw = torch.empty((T, 32), dtype=torch.bfloat16, device=dev)
        self._ws_gdn_araw = torch.empty((T, 32), dtype=torch.bfloat16, device=dev)
        self._ws_gdn_core = torch.empty((T, 32, 128), dtype=torch.float32, device=dev)
        self._ws_gdn_gated = torch.empty((T, 4096), dtype=torch.float16, device=dev)
        self._ws_attn_out = torch.empty((T, 2048), dtype=torch.float32, device=dev)
        self._ws_W = torch.empty((32, NC, 32, 128), dtype=torch.bfloat16, device=dev)
        self._ws_U = torch.empty((32, NC, 32, 128), dtype=torch.bfloat16, device=dev)
        self._ws_Q_dec = torch.empty((32, NC, 32, 128), dtype=torch.bfloat16, device=dev)
        self._ws_K_scl = torch.empty((32, NC, 32, 128), dtype=torch.bfloat16, device=dev)
        self._ws_QK = torch.empty((32, NC, 32, 32), dtype=torch.bfloat16, device=dev)
        self._ws_gcum = torch.empty((32, NC, 32), dtype=torch.float32, device=dev)
        self._ws_gl_exp = torch.empty((32, NC), dtype=torch.float32, device=dev)
        # QSA workspace
        self._ws_qsa_qg = torch.empty((T, 8192), dtype=torch.float32, device=dev)
        self._ws_qsa_k = torch.empty((T, 512), dtype=torch.float32, device=dev)
        self._ws_qsa_v = torch.empty((T, 512), dtype=torch.float32, device=dev)
        self._ws_qsa_qf16 = torch.empty((T, 16, 256), dtype=torch.float16, device=dev)
        self._ws_qsa_kf16 = torch.empty((T, 2, 256), dtype=torch.float16, device=dev)
        self._ws_qsa_out = torch.empty((T, 16, 256), dtype=torch.float32, device=dev)
        self._ws_T = T

    def _load_weights(self):
        rt = self.runtime
        rdata = rt._pool_values["rdata"]
        idx_path = resolve_artifact_path(rt.artifact, rt.manifest["rdata"]["index"])
        index_data = json.loads(Path(idx_path).read_text())
        by_key = {e["key"]: e for e in index_data["entries"]}
        by_buf = {e["buffer"]: e for e in index_data["entries"]}

        def get_node_tensor(nid: str) -> torch.Tensor:
            if nid in by_key:
                return _view_rdata(rdata, by_key[nid])
            if nid in by_buf:
                return _view_rdata(rdata, by_buf[nid])
            for k, e in by_key.items():
                if k == nid or k.startswith(nid + "."):
                    return _view_rdata(rdata, e)
            raise KeyError(f"Cannot resolve rdata tensor for node {nid!r}")

        mod = rt.ir_module
        self.embed_tokens = get_node_tensor("w_model_language_model_embed_tokens_weight")
        self.lm_head = get_node_tensor("w_lm_head_weight")
        self.final_hc_norm = get_node_tensor("w_model_language_model_hyper_connection_mixer_hc_norm_weight")
        self.final_hc_down = get_node_tensor("w_model_language_model_hyper_connection_mixer_input_mix_weight_down_weight")
        self.final_hc_up = get_node_tensor("w_model_language_model_hyper_connection_mixer_input_mix_weight_up_weight")

        # PLE layer 1 weights
        self.ple_key_proj = get_node_tensor("w_model_language_model_layers_1_ple_key_proj_weight")
        self.ple_value_proj = get_node_tensor("w_model_language_model_layers_1_ple_value_proj_weight")
        ple_gate_node = mod.node_map["n345"]
        self.ple_norm_key = get_node_tensor(ple_gate_node.inputs[2]).view(4, 2048).contiguous()
        self.ple_norm_query = get_node_tensor(ple_gate_node.inputs[3]).view(4, 2048).contiguous()
        ple_gn_node = mod.node_map["n362.ple_gated_norm"]
        self.ple_norm_conv = get_node_tensor(ple_gn_node.inputs[2]).view(4, 2048).contiguous()
        ple_sc_node = mod.node_map["layer_1_ple_short_conv"]
        self.ple_conv1d = get_node_tensor(ple_sc_node.inputs[2]).view(8192, 4).contiguous()

        linear_map = {
            3: "mlp_gate", 4: "experts_down", 5: "shared_gate", 6: "shared_up", 7: "shared_down",
            8: "in_proj_b", 9: "in_proj_a", 10: "conv1d", 11: "A_log", 12: "dt_bias",
            13: "attn_norm", 14: "out_proj", 15: "attn_hc_norm", 16: "attn_hc_up",
            17: "mlp_hc_norm", 18: "mlp_hc_up", 19: "experts_gate", 20: "experts_up",
            21: "in_proj_qkvz", 22: "attn_hc_down_inject", 23: "mlp_hc_down_inject",
            24: "shared_expert_gate",
        }
        qsa_map = {
            7: "mlp_gate", 8: "experts_down", 9: "shared_gate", 10: "shared_up", 11: "shared_down",
            12: "q_proj", 13: "k_proj", 14: "v_proj", 15: "o_proj",
            16: "attn_hc_norm", 17: "attn_hc_up", 18: "mlp_hc_norm", 19: "mlp_hc_up",
            20: "experts_gate", 21: "experts_up", 22: "indexer_q_proj", 23: "indexer_k_proj",
            24: "attn_hc_down_inject", 25: "mlp_hc_down_inject",
            26: "index_q_norm", 27: "index_k_norm", 28: "k_norm", 29: "q_norm",
            30: "shared_expert_gate",
        }

        layer_nodes = []
        for node in mod.nodes:
            if node.op == "tir.call" and node.id.startswith("layer_") and node.id.endswith("_call"):
                layer_nodes.append((int(node.id.split("_")[1]), node))
        layer_nodes.sort(key=lambda x: x[0])

        self.layers: list[_LayerWeights] = []
        for idx, node in layer_nodes:
            callee = str(node.attrs["callee"])
            is_linear = "linear" in callee
            state_lid = int(mod.node_map[node.inputs[2]].attrs["value"])
            pmap = linear_map if is_linear else qsa_map
            wdict = {}
            for pos, name in pmap.items():
                wdict[name] = get_node_tensor(node.inputs[pos])
            self.layers.append(_LayerWeights(idx, "linear" if is_linear else "qsa", state_lid, wdict))

        half = 32
        self.inv_freq = (1.0 / (1e7 ** (torch.arange(0, half, dtype=torch.float64, device=self.device) / half))).float().contiguous()

    def _quant_linear(self, x_f16: torch.Tensor, w_u8: torch.Tensor, K: int, out: torch.Tensor | None = None) -> torch.Tensor:
        M = x_f16.shape[0]
        N, row_bytes = w_u8.shape
        if out is None:
            out = torch.empty((M, N), dtype=torch.float32, device=self.device)
        is_q6 = (row_bytes == (K // 256) * 210)
        if self._hip is not None and M >= 64 and (N % 128 == 0) and (K % 256 == 0):
            stream = torch.cuda.current_stream().cuda_stream
            if is_q6:
                self._hip.launch_dense_q6k_f16_wmma(x_f16.data_ptr(), w_u8.data_ptr(), out.data_ptr(), M, N, K, stream)
            else:
                self._hip.launch_dense_q4k_f16_wmma(x_f16.data_ptr(), w_u8.data_ptr(), out.data_ptr(), M, N, K, stream)
            return out
        if is_q6:
            BM = 64
            BN = 64 if (N % 64 == 0) else 32
            _q6_k_wmma_gemm_kernel[(triton.cdiv(M, BM), N // BN)](
                x_f16, w_u8, out, M, N, K, BM, BN, num_warps=8, num_stages=2
            )
        else:
            BN = 64 if (N % 64 == 0) else 32
            BM = 64
            nw = 4 if (M <= 512 and N >= 4096) else 8
            _q4_k_wmma_gemm_kernel[(triton.cdiv(M, BM), N // BN)](
                x_f16, w_u8, out, M, N, K, BM, BN, num_warps=nw, num_stages=2
            )
        return out

    def _hyper_mix(self, streams: torch.Tensor, hc_norm_w: torch.Tensor, down_w: torch.Tensor, up_w: torch.Tensor,
                   inject: bool, prev_delta: torch.Tensor | None = None, prev_inj: torch.Tensor | None = None,
                   write_f32: bool = True, write_bf16: bool = False):
        """Fused (optional prev hyper_inject) + coalesced HIP grouped norm + down + fused HIP BF16 WMMA up+collapse."""
        T = streams.shape[0]
        nbf16 = self._ws_norm_bf16[:T]
        down_act = self._ws_down_act[:T]
        inj_out = self._ws_inj[:T]
        mixed = self._ws_mixed[:T]
        mixed_f16 = self._ws_mixed_f16[:T]
        mixed_bf16 = self._ws_mixed_bf16[:T]
        down_buf = self._ws_hc_down_260[:T] if inject else self._ws_hc_down_256[:T]

        if self._hip is not None and T >= 32:
            stream = torch.cuda.current_stream().cuda_stream
            if streams.dtype == torch.bfloat16:
                self._hip.launch_hc_inject_norm_bf16_hip(
                    streams.data_ptr(),
                    prev_delta.data_ptr() if prev_delta is not None else 0,
                    prev_inj.data_ptr() if prev_inj is not None else 0,
                    hc_norm_w.data_ptr(),
                    nbf16.data_ptr(),
                    T, stream,
                )
            else:
                self._hip.launch_hc_inject_norm_hip(
                    streams.data_ptr(),
                    prev_delta.data_ptr() if prev_delta is not None else 0,
                    prev_inj.data_ptr() if prev_inj is not None else 0,
                    hc_norm_w.data_ptr(),
                    nbf16.data_ptr(),
                    T, stream,
                )
            torch.matmul(nbf16, down_w.T, out=down_buf)
            _hc_down_gate_kernel[(T,)](down_buf, down_act, inj_out, T, inject, num_warps=4)
            self._hip.launch_hc_up_collapse_bf16_wmma(
                down_act.data_ptr(), up_w.data_ptr(), nbf16.data_ptr(),
                mixed.data_ptr() if write_f32 else 0,
                mixed_f16.data_ptr(),
                mixed_bf16.data_ptr() if write_bf16 else 0,
                T, stream,
            )
            return mixed, (inj_out if inject else None)

        up_buf = self._ws_hc_up[:T]
        if prev_delta is not None:
            _hc_inject_and_norm_kernel[(4, T)](streams, prev_delta, prev_inj, hc_norm_w, nbf16, T, num_warps=8)
        else:
            _hc_norm_bf16_kernel[(4, T)](streams, hc_norm_w, nbf16, T, num_warps=8)
        torch.matmul(nbf16, down_w.T, out=down_buf)
        _hc_down_gate_kernel[(T,)](down_buf, down_act, inj_out, T, inject, num_warps=4)
        torch.matmul(down_act, up_w.T, out=up_buf)
        _hc_gate_collapse_kernel[(8, T)](
            nbf16, up_buf, mixed, mixed_f16, mixed_bf16, T, write_f32, write_bf16, num_warps=4
        )
        return mixed, (inj_out if inject else None)

    def _start_ple_gather_async(self, token_ids: list[int], state):
        """Launch CPU PLE n-gram table gather on a background thread overlapped with Layer 0."""
        T = len(token_ids)
        table, _ = self.runtime._tables[0]
        raw_cpu = torch.empty((T, 16, 88), dtype=torch.uint8, pin_memory=True)
        ctx_in = list(state.context)
        ctx_out: list[list[int]] = []

        def _worker():
            raw_mv = memoryview(raw_cpu.numpy()).cast("B")
            row_total = 16 * 88
            ctx = ctx_in
            for i, tok in enumerate(token_ids):
                table.gather_into(tok, ctx, raw_mv[i * row_total:(i + 1) * row_total])
                ctx = [*ctx[1:], tok]
            raw_mv.release()
            ctx_out.append(ctx)

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        return th, raw_cpu, ctx_out

    def _apply_ple_layer1(self, streams: torch.Tensor, token_ids: list[int], state, pre_gathered=None) -> torch.Tensor:
        T = len(token_ids)
        if pre_gathered is not None:
            th, raw_cpu, ctx_out = pre_gathered
            th.join()
            state.context[:] = ctx_out[0]
        else:
            table, _ = self.runtime._tables[0]
            raw_cpu = torch.empty((T, 16, 88), dtype=torch.uint8, pin_memory=True)
            raw_mv = memoryview(raw_cpu.numpy()).cast("B")
            row_total = 16 * 88
            ctx = list(state.context)
            for i, tok in enumerate(token_ids):
                table.gather_into(tok, ctx, raw_mv[i * row_total:(i + 1) * row_total])
                ctx = [*ctx[1:], tok]
            raw_mv.release()
            state.context[:] = ctx
        raw_gpu = raw_cpu.to(self.device, non_blocking=True)
        emb_f16 = torch.empty((T, 2048), dtype=torch.float16, device=self.device)
        _q5_0_dequant_ple_kernel[(T, 16)](raw_gpu, emb_f16, T, num_warps=4)

        key_raw = self._quant_linear(emb_f16, self.ple_key_proj, 2048)
        val = self._quant_linear(emb_f16, self.ple_value_proj, 2048)
        raw = torch.empty((T, 8192), dtype=torch.float32, device=self.device)
        normed = torch.empty((T, 8192), dtype=torch.float32, device=self.device)
        _ple_gate_and_norm_kernel[(4, T)](
            key_raw, streams, val, self.ple_norm_key, self.ple_norm_query, self.ple_norm_conv,
            raw, normed, T, num_warps=8,
        )
        hist = state.history[0]
        _ple_conv_add_kernel[(32, T)](streams, raw, normed, hist, self.ple_conv1d, T, num_warps=4)
        if T >= 9:
            hist.copy_(normed[T - 9:T])
        else:
            hist.copy_(torch.cat([hist, normed], dim=0)[-9:])
        return streams

    def _run_linear_attn(self, x: torch.Tensor, lw: _LayerWeights, state) -> torch.Tensor:
        T = x.shape[0]
        w = lw.w
        lid = lw.state_layer_id
        x_f16 = self._ws_mixed_f16[:T]
        x_bf16 = self._ws_mixed_bf16[:T]
        qkvz = self._ws_qkvz[:T]
        self._quant_linear(x_f16, w["in_proj_qkvz"], 2048, out=qkvz)

        conv_state_flat = state.gdn.convolution[lid]
        q = self._ws_gdn_q[:T]
        k = self._ws_gdn_k[:T]
        v = self._ws_gdn_v[:T]
        _gdn_conv1d_silu_qknorm_kernel[(64, T)](qkvz, conv_state_flat, w["conv1d"].view(8192, 4), q, k, v, T, num_warps=4)
        if T >= 3:
            _gdn_update_conv_state_kernel[(64,)](qkvz, conv_state_flat, T, num_warps=4)
        else:
            prev3 = conv_state_flat.permute(1, 0, 2).reshape(3, 8192).contiguous()
            padded_tail = torch.cat([prev3, qkvz[:, :8192]], dim=0)[-3:]
            conv_state_flat.copy_(padded_tail.reshape(3, 1024, 8).permute(1, 0, 2))

        b_raw = self._ws_gdn_braw[:T]
        a_raw = self._ws_gdn_araw[:T]
        torch.matmul(x_bf16, w["in_proj_b"].T, out=b_raw)
        torch.matmul(x_bf16, w["in_proj_a"].T, out=a_raw)
        beta = self._ws_gdn_beta[:T]
        g = self._ws_gdn_g[:T]
        _gdn_beta_g_kernel[(triton.cdiv(T, 32),)](b_raw, a_raw, w["A_log"], w["dt_bias"], beta, g, T, num_warps=4)

        rec_state = state.gdn.recurrent[lid].view(32, 128, 128)
        core_out = self._ws_gdn_core[:T]
        if T <= 32:
            _gdn_serial_short_kernel[(32, 128 // 32)](
                q, k, v, beta, g, rec_state, core_out, T, 32, num_warps=4
            )
        else:
            NC = (T + 31) // 32
            stride_h = self._ws_NC
            _gdn_wy_fsub_c32_kernel[(32, NC)](
                k, v, beta, g, self._ws_W, self._ws_U, self._ws_gcum, self._ws_gl_exp, T, NC, stride_h, num_warps=4
            )
            _gdn_wy_qk_kscl_c32_kernel[(32, NC)](
                q, k, self._ws_gcum, self._ws_Q_dec, self._ws_K_scl, self._ws_QK, T, NC, stride_h, num_warps=4
            )
            _gdn_wy_recurrence_c32_kernel[(32, 128 // 32)](
                self._ws_W, self._ws_U, self._ws_Q_dec, self._ws_K_scl, self._ws_QK, self._ws_gl_exp,
                rec_state, core_out, T, NC, stride_h, 32, num_warps=4, num_stages=1,
            )

        gated_f16 = self._ws_gdn_gated[:T]
        _gdn_out_norm_gate_kernel[(32, T)](core_out, qkvz, w["attn_norm"], gated_f16, T, num_warps=4)
        return self._quant_linear(gated_f16, w["out_proj"], 4096, out=self._ws_attn_out[:T])

    def _apply_partial_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :32]
        x2 = x[..., 32:64]
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        return torch.cat([r1, r2, x[..., 64:]], dim=-1)

    def _run_qsa_attn(self, x: torch.Tensor, lw: _LayerWeights, state, pos0: int) -> torch.Tensor:
        T = x.shape[0]
        w = lw.w
        lid = lw.state_layer_id
        x_f16 = self._ws_mixed_f16[:T]
        x_bf16 = self._ws_mixed_bf16[:T]

        qg = self._ws_qsa_qg[:T]
        k_raw = self._ws_qsa_k[:T]
        v_raw = self._ws_qsa_v[:T]
        self._quant_linear(x_f16, w["q_proj"], 2048, out=qg)
        self._quant_linear(x_f16, w["k_proj"], 2048, out=k_raw)
        self._quant_linear(x_f16, w["v_proj"], 2048, out=v_raw)

        q_f16 = self._ws_qsa_qf16[:T]
        k_f16 = self._ws_qsa_kf16[:T]
        _qsa_norm_rope_f16_kernel[(16, T)](qg, w["q_norm"], self.inv_freq, q_f16, T, pos0, 16, 512, num_warps=4)
        _qsa_norm_rope_f16_kernel[(2, T)](k_raw, w["k_norm"], self.inv_freq, k_f16, T, pos0, 2, 256, num_warps=4)

        raw_k = torch.matmul(x_bf16, w["indexer_k_proj"].T).contiguous()

        kv_caches = state.paged.kv_caches
        idx_caches = state.index.kv_caches
        bt_paged = state.paged.block_table[0]
        bt_index = state.index.block_table[0]
        total_len = pos0 + T

        if self._hip is not None:
            self._hip.launch_qsa_write_paged_kv_hip(
                k_f16.data_ptr(), v_raw.data_ptr(), raw_k.data_ptr(),
                kv_caches.data_ptr(), idx_caches.data_ptr(),
                bt_paged.data_ptr(), bt_index.data_ptr(),
                T, pos0, lid, torch.cuda.current_stream().cuda_stream,
            )
        else:
            v_f16 = v_raw.view(T, 2, 256).to(torch.float16)
            kv_view = kv_caches.view(kv_caches.shape[0], 10, 2, 256, 2, 256)
            idx_view = idx_caches.view(idx_caches.shape[0], 10, 2, 256, 1, 128)
            cur = 0
            while cur < T:
                gpos = pos0 + cur
                lblk = gpos // 256
                boff = gpos % 256
                take = min(T - cur, 256 - boff)
                pblk = int(bt_paged[lblk].item())
                iblk = int(bt_index[lblk].item())
                kv_view[pblk, lid, 0, boff:boff + take] = k_f16[cur:cur + take]
                kv_view[pblk, lid, 1, boff:boff + take] = v_f16[cur:cur + take]
                idx_view[iblk, lid, 0, boff:boff + take] = raw_k.view(T, 1, 128)[cur:cur + take]
                cur += take

        out = self._ws_qsa_out[:T]
        BM = 128 if (total_len <= 2048 and T >= 512) else 64
        BN = 64
        if total_len <= 2048:
            _qsa_flash_attn_causal_kernel[(16, triton.cdiv(T, BM))](
                q_f16, kv_caches, bt_paged, out, T, pos0, total_len, lid, 256.0 ** -0.5, BM, BN,
                num_warps=8 if BM == 128 else 4,
            )
        else:
            idx_view = idx_caches.view(idx_caches.shape[0], 10, 2, 256, 1, 128)
            n_blks = (total_len + 255) // 256
            # Fully vectorized BF16 QSA indexer + sorted topk + direct paged KV FlashAttention!
            idx_q = torch.matmul(x_bf16, w["indexer_q_proj"].T).float().view(T, 4, 128)
            idx_q = idx_q * torch.rsqrt((idx_q * idx_q).mean(dim=-1, keepdim=True) + 1e-6) * w["index_q_norm"].view(1, 1, 128)
            positions = torch.arange(pos0, pos0 + T, dtype=torch.float32, device=self.device)
            angles = positions[:, None] * self.inv_freq[None, :]
            cos = torch.cos(angles).unsqueeze(1)
            sin = torch.sin(angles).unsqueeze(1)
            n_groups = total_len // 4
            pblks = bt_index[:n_blks].long()
            rk_all = idx_view[pblks, lid, 0].reshape(n_blks * 256, 128)[:n_groups * 4].float()
            pooled = rk_all.view(n_groups, 4, 128).mean(dim=1).to(torch.bfloat16).float()
            k_norm_w = 1.0 + w["index_k_norm"].float()
            p_rms = torch.rsqrt((pooled * pooled).mean(dim=-1, keepdim=True) + 1e-6)
            pk = (pooled * p_rms * k_norm_w.unsqueeze(0)).to(torch.bfloat16).float()
            g_pos = torch.arange(0, n_groups, dtype=torch.float32, device=self.device) * 4.0
            g_ang = g_pos[:, None] * self.inv_freq[None, :]
            pk_bf = self._apply_partial_rope(
                pk.unsqueeze(1), torch.cos(g_ang).unsqueeze(1), torch.sin(g_ang).unsqueeze(1)
            ).squeeze(1).to(torch.bfloat16)
            iq_bf = self._apply_partial_rope(idx_q, cos, sin).to(torch.bfloat16)
            scores_all = torch.relu(torch.matmul(iq_bf.reshape(T * 4, 128), pk_bf.T).float()).view(T, 4, n_groups).sum(dim=1)
            n_qblocks = triton.cdiv(T, BM)
            if n_qblocks * BM > T:
                pad_t = n_qblocks * BM - T
                scores_pad = torch.cat([scores_all, torch.full((pad_t, n_groups), -1e9, device=self.device)], dim=0)
            else:
                scores_pad = scores_all
            b_sc = scores_pad.view(n_qblocks, BM, n_groups).max(dim=1).values
            qb_ids = torch.arange(n_qblocks, device=self.device)
            b_start = pos0 + qb_ids * BM
            b_end = torch.clamp(pos0 + (qb_ids + 1) * BM - 1, max=pos0 + T - 1)
            g_ends = torch.arange(0, n_groups, device=self.device) * 4 + 3
            b_sc = torch.where(g_ends[None, :] <= b_end[:, None], b_sc, torch.full_like(b_sc, -1e9))
            b_sc = torch.where((g_ends[None, :] >= b_start[:, None]) & (g_ends[None, :] <= b_end[:, None]), torch.full_like(b_sc, 1e9), b_sc)
            k_sel = min(512, n_groups)
            _, top_idx = torch.topk(b_sc, k=k_sel, dim=-1, largest=True, sorted=False)
            sel_groups = torch.sort(top_idx, dim=-1).values.to(torch.int32).contiguous()
            _qsa_flash_attn_sparse_kernel[(16, n_qblocks)](
                q_f16, kv_caches, bt_paged, sel_groups, out, T, pos0, total_len, lid, k_sel, 256.0 ** -0.5, BM, BN, num_warps=4
            )

        gated_f16 = self._ws_gdn_gated[:T]
        _qsa_out_gate_f16_kernel[(16, T)](out, qg, gated_f16, T, num_warps=4)
        return self._quant_linear(gated_f16, w["o_proj"], 4096, out=self._ws_attn_out[:T])

    def _run_moe(self, x: torch.Tensor, lw: _LayerWeights) -> torch.Tensor:
        T = x.shape[0]
        w = lw.w
        router_logits = self._ws_router_logits[:T]
        torch.matmul(x, w["mlp_gate"].T, out=router_logits)

        mid = self._ws_moe_mid[:T * 8]
        down_sorted = self._ws_moe_down[:T * 8]
        down_w = w["experts_down"]
        is_q6 = (down_w.shape[2] == 420)
        x_f16 = self._ws_mixed_f16[:T]

        if self._hip is not None and T >= 64:
            stream = torch.cuda.current_stream().cuda_stream
            tile_bm = 64 if T > 512 else 32
            inv_order = self._ws_inv_order[:T * 8]
            self._hip.launch_moe_route_sort_tiles(
                router_logits.data_ptr(),
                self._ws_topk_ids.data_ptr(),
                self._ws_topk_w.data_ptr(),
                self._ws_exp_counts.data_ptr(),
                self._ws_write_cursor.data_ptr(),
                self._ws_sorted_tok.data_ptr(),
                self._ws_sorted_w.data_ptr(),
                inv_order.data_ptr(),
                self._ws_tile_exp.data_ptr(),
                self._ws_tile_off.data_ptr(),
                self._ws_tile_len.data_ptr(),
                self._ws_d_num_tiles.data_ptr(),
                T, tile_bm, stream,
            )
            max_tiles = min(256 + (T * 8) // tile_bm, T * 8)
            self._hip.launch_moe_gate_up_q4k_f16_wmma(
                x_f16.data_ptr(),
                w["experts_gate"].data_ptr(), w["experts_up"].data_ptr(), mid.data_ptr(),
                self._ws_sorted_tok.data_ptr(), self._ws_tile_exp.data_ptr(),
                self._ws_tile_off.data_ptr(), self._ws_tile_len.data_ptr(),
                self._ws_d_num_tiles.data_ptr(),
                max_tiles, tile_bm, 512, 2048, stream,
            )
            if is_q6:
                self._hip.launch_moe_down_q6k_f16_wmma(
                    mid.data_ptr(),
                    down_w.data_ptr(), down_sorted.data_ptr(), self._ws_sorted_w.data_ptr(),
                    self._ws_tile_exp.data_ptr(), self._ws_tile_off.data_ptr(), self._ws_tile_len.data_ptr(),
                    self._ws_d_num_tiles.data_ptr(),
                    max_tiles, tile_bm, T * 8, 2048, 512, stream,
                )
            else:
                self._hip.launch_moe_down_q4k_f16_wmma(
                    mid.data_ptr(),
                    down_w.data_ptr(), down_sorted.data_ptr(), self._ws_sorted_w.data_ptr(),
                    self._ws_tile_exp.data_ptr(), self._ws_tile_off.data_ptr(), self._ws_tile_len.data_ptr(),
                    self._ws_d_num_tiles.data_ptr(),
                    max_tiles, tile_bm, T * 8, 2048, 512, stream,
                )
        else:
            probs = torch.softmax(router_logits, dim=-1)
            topk_w, topk_ids = torch.topk(probs, k=8, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
            BM = 32
            flat_ids = topk_ids.reshape(-1)
            order = torch.argsort(flat_ids, stable=True)
            inv_order = torch.empty((T * 8,), device=self.device, dtype=torch.int32)
            inv_order[order] = self._ws_arange8[:T * 8]
            sorted_tok = (order >> 3).to(torch.int32).contiguous()
            sorted_w = topk_w.reshape(-1)[order].contiguous()
            counts = torch.bincount(flat_ids, minlength=256)
            offsets = torch.cumsum(counts, dim=0) - counts
            tiles_per_exp = (counts + (BM - 1)) // BM
            nz = tiles_per_exp > 0
            nz_exp = torch.nonzero(nz, as_tuple=False).squeeze(-1).to(torch.int32)
            nz_tpe = tiles_per_exp[nz]
            nz_cnt = counts[nz]
            nz_off = offsets[nz]
            tile_exp = torch.repeat_interleave(nz_exp, nz_tpe).contiguous()
            num_tiles = int(tile_exp.numel())
            tile_starts = torch.cumsum(nz_tpe, dim=0) - nz_tpe
            tile_base = torch.repeat_interleave(tile_starts, nz_tpe)
            local_ti = torch.arange(num_tiles, device=self.device, dtype=torch.int64) - tile_base
            exp_off_rep = torch.repeat_interleave(nz_off, nz_tpe)
            exp_cnt_rep = torch.repeat_interleave(nz_cnt, nz_tpe)
            tile_off = (exp_off_rep + local_ti * BM).to(torch.int32).contiguous()
            tile_len = torch.clamp(exp_cnt_rep - local_ti * BM, max=BM).to(torch.int32).contiguous()
            _moe_gate_up_q4k_kernel[(num_tiles, 512 // 32)](
                x_f16, w["experts_gate"], w["experts_up"], mid,
                sorted_tok, tile_exp, tile_off, tile_len,
                512, 2048, BM, 32, num_warps=4,
            )
            if is_q6:
                _moe_down_q6k_seq_kernel[(num_tiles, 2048 // 64)](
                    mid, down_w, down_sorted, sorted_w, tile_exp, tile_off, tile_len,
                    2048, 512, BM, 64, num_warps=8,
                )
            else:
                _moe_down_q4k_seq_kernel[(num_tiles, 2048 // 64)](
                    mid, down_w, down_sorted, sorted_w, tile_exp, tile_off, tile_len,
                    2048, 512, BM, 64, num_warps=8,
                )

        # Shared expert (fused gate+up+silu -> fp16) + fused gather_sum8_shared
        sg_raw = self._ws_sg_raw[:T]
        torch.matmul(x, w["shared_expert_gate"].view(2048, 1), out=sg_raw)
        sg = torch.sigmoid_(sg_raw.squeeze(-1))
        sh_mid = self._ws_sh_mid[:T]
        if self._hip is not None and T >= 64:
            self._hip.launch_dense_q4k_gate_up_silu_f16_wmma(
                x_f16.data_ptr(), w["shared_gate"].data_ptr(), w["shared_up"].data_ptr(),
                sh_mid.data_ptr(), T, 512, 2048, torch.cuda.current_stream().cuda_stream,
            )
        else:
            _q4_k_gate_up_silu_kernel[(triton.cdiv(T, 64), 512 // 32)](
                x_f16, w["shared_gate"], w["shared_up"], sh_mid, T, 512, 2048, 64, 32, num_warps=4
            )
        sh_down = self._ws_sh_down[:T]
        self._quant_linear(sh_mid, w["shared_down"], 512, out=sh_down)
        moe_out = self._ws_moe_out[:T]
        _moe_gather_sum8_shared_kernel[(8, T)](down_sorted, inv_order, sh_down, sg, moe_out, T, 2048, num_warps=4)
        return moe_out

    def prefill(self, token_ids: Sequence[int], state, *, chunk_size: int = 2048, return_all_streams: bool = False):
        """Prefill a prompt of token_ids into ``state`` and return (logits[1, V], next_token[1])."""
        tokens = [int(t) for t in token_ids]
        total_t = len(tokens)
        if total_t == 0:
            raise ValueError("prefill requires at least 1 token")
        if state.length + total_t > self.runtime._capacity:
            raise RuntimeError(f"prefill length {state.length + total_t} exceeds artifact cache capacity {self.runtime._capacity}")

        self._ensure_workspace(min(total_t, chunk_size))
        last_streams = None
        all_streams_chunks: list[torch.Tensor] | None = [] if return_all_streams else None
        pos = 0
        while pos < total_t:
            end = min(pos + chunk_size, total_t)
            chunk_toks = tokens[pos:end]
            T = len(chunk_toks)
            pos0 = state.length

            tok_gpu = torch.tensor(chunk_toks, dtype=torch.int32, device=self.device)
            streams = torch.empty((T, 4, 2048), dtype=torch.float32, device=self.device)
            _q4_k_embed_batch_kernel[(T, 2048 // 256)](tok_gpu, self.embed_tokens, streams, T, 2048, num_warps=4)
            ple_async = self._start_ple_gather_async(chunk_toks, state)

            prev_delta = None
            prev_inj = None
            for lw in self.layers:
                if lw.layer_idx == 1:
                    if prev_delta is not None:
                        streams = streams + prev_delta.unsqueeze(1) * prev_inj.unsqueeze(-1)
                        prev_delta = prev_inj = None
                    streams = self._apply_ple_layer1(streams, chunk_toks, state, pre_gathered=ple_async)
                    if self._hip is not None and T >= 32:
                        streams = streams.to(torch.bfloat16)
                mixed, inj = self._hyper_mix(
                    streams, lw.w["attn_hc_norm"], lw.w["attn_hc_down_inject"], lw.w["attn_hc_up"],
                    inject=True, prev_delta=prev_delta, prev_inj=prev_inj, write_f32=False, write_bf16=True,
                )
                if lw.kind == "linear":
                    attn_out = self._run_linear_attn(mixed, lw, state)
                else:
                    attn_out = self._run_qsa_attn(mixed, lw, state, pos0)
                mixed, inj = self._hyper_mix(
                    streams, lw.w["mlp_hc_norm"], lw.w["mlp_hc_down_inject"], lw.w["mlp_hc_up"],
                    inject=True, prev_delta=attn_out, prev_inj=inj,
                )
                mlp_out = self._run_moe(mixed, lw)
                prev_delta, prev_inj = mlp_out, inj

            if prev_delta is not None:
                streams = streams.float() + prev_delta.unsqueeze(1) * prev_inj.unsqueeze(-1)
            elif streams.dtype != torch.float32:
                streams = streams.float()

            new_len = pos0 + T
            state.paged.seq_lens.fill_(new_len)
            state.paged.slot_mapping.fill_(new_len - 1)
            state.index.seq_lens.fill_(new_len)
            state.index.slot_mapping.fill_(new_len - 1)
            state.length = new_len
            last_streams = streams[-1:].contiguous()
            if all_streams_chunks is not None:
                all_streams_chunks.append(streams.contiguous())
            pos = end

        final_hidden, _ = self._hyper_mix(last_streams, self.final_hc_norm, self.final_hc_down, self.final_hc_up, inject=False)
        V = self.lm_head.shape[0]
        logits = torch.empty((1, V), dtype=torch.float32, device=self.device)
        _q6_k_gemv_1tok_kernel[(triton.cdiv(V, 4),)](final_hidden.view(2048), self.lm_head, logits.view(V), V, 2048, num_warps=4)
        next_token = logits.argmax(dim=-1).to(torch.int32)
        if all_streams_chunks is not None:
            return logits, next_token, torch.cat(all_streams_chunks, dim=0)
        return logits, next_token
