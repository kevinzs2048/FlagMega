# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD RDNA3/4 direct-bank routed expert kernels (Q4_K / Q6_K x ggml_q8_1 via v_dot4_i32_iu8)."""

import triton
import triton.language as tl
from triton.language.extra import libdevice
import triton.experimental.tle.language as tle


@triton.jit
def _amd_dot4(codes, words, acc):
    return tl.inline_asm_elementwise(
        "v_dot4_i32_iu8 $0, $1, $2, $3 neg_lo:[1,1,0]", "=v,v,v,v",
        [codes.to(tl.int32, bitcast=True), words, acc],
        dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _q8_quant_q4_lds(source, words_lds, d_lds, s_lds, K: tl.constexpr, DST_GROUP_OFF: tl.constexpr = 0):
    GROUPS: tl.constexpr = K // 32
    CHUNK: tl.constexpr = 16 if GROUPS >= 16 else GROUPS
    for g0 in tl.range(0, GROUPS, CHUNK, loop_unroll_factor=1):
        g = g0 + tl.arange(0, CHUNK)
        x = tl.load(source + g[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
        maximum = tl.max(tl.abs(x), axis=1)
        scale_raw = maximum * (1.0 / 127.0)
        q = libdevice.round(x / tl.where(scale_raw > 0.0, scale_raw, 1.0)[:, None]).to(tl.int32)
        d_x = scale_raw.to(tl.float16).to(tl.float32)
        sum32 = tl.sum(q, axis=1)
        q_u32 = (q & 0xFF).to(tl.uint32)
        shift = (tl.arange(0, 4)[None, None, :] * 8).to(tl.uint32)
        packed = tl.sum(tl.reshape(q_u32, (CHUNK, 8, 4)) << shift, axis=2).to(tl.int32, bitcast=True)
        dg = DST_GROUP_OFF + g
        tl.store(tle.gpu.local_ptr(words_lds, (dg[:, None] * 8 + tl.arange(0, 8)[None, :],)), packed)
        tl.store(tle.gpu.local_ptr(d_lds, (dg,)), d_x)
        tl.store(tle.gpu.local_ptr(s_lds, (dg,)), sum32.to(tl.float32) * d_x)


@triton.jit
def _q8_quant_q6_lds(source, words_lds, d_lds, sum16_lds, K: tl.constexpr, DST_GROUP_OFF: tl.constexpr = 0):
    GROUPS: tl.constexpr = K // 32
    CHUNK: tl.constexpr = 16 if GROUPS >= 16 else GROUPS
    for g0 in tl.range(0, GROUPS, CHUNK, loop_unroll_factor=1):
        g = g0 + tl.arange(0, CHUNK)
        x = tl.load(source + g[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
        maximum = tl.max(tl.abs(x), axis=1)
        scale_raw = maximum * (1.0 / 127.0)
        q = libdevice.round(x / tl.where(scale_raw > 0.0, scale_raw, 1.0)[:, None]).to(tl.int32)
        d_x = scale_raw.to(tl.float16).to(tl.float32)
        sum16 = tl.sum(tl.reshape(q, (CHUNK, 2, 16)), axis=2)
        q_u32 = (q & 0xFF).to(tl.uint32)
        shift = (tl.arange(0, 4)[None, None, :] * 8).to(tl.uint32)
        packed = tl.sum(tl.reshape(q_u32, (CHUNK, 8, 4)) << shift, axis=2).to(tl.int32, bitcast=True)
        dg = DST_GROUP_OFF + g
        tl.store(tle.gpu.local_ptr(words_lds, (dg[:, None] * 8 + tl.arange(0, 8)[None, :],)), packed)
        tl.store(tle.gpu.local_ptr(d_lds, (dg,)), d_x)
        tl.store(tle.gpu.local_ptr(sum16_lds, (dg[:, None] * 2 + tl.arange(0, 2)[None, :],)), sum16)


@triton.jit
def _q4_k_q8_rows8(words_lds, d_lds, s_lds, weight, rows8, K: tl.constexpr, GROUP_OFF: tl.constexpr = 0):
    PAIRS: tl.constexpr = K // 64
    G: tl.constexpr = 16 if PAIRS >= 16 else PAIRS
    rows = rows8[:, None]
    pair = tl.arange(0, G)[None, :]
    q64 = weight.to(tl.pointer_type(tl.uint64))
    w32 = weight.to(tl.pointer_type(tl.uint32))
    acc = tl.zeros((8, G), tl.float32)
    for pair0 in tl.range(0, PAIRS, G):
        p = pair0 + pair
        block = p // 4
        in_block = p % 4
        h_idx = (rows // 4 + block * 36).to(tl.int64)
        h0 = tl.load(w32 + h_idx, cache_modifier=".cg")
        h1 = tl.load(w32 + h_idx + 1, cache_modifier=".cg")
        h2 = tl.load(w32 + h_idx + 2, cache_modifier=".cg")
        h3 = tl.load(w32 + h_idx + 3, cache_modifier=".cg")
        delta = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        dmin = (h0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        shift_pair = (in_block % 2) * 16
        s0p = h1 >> shift_pair
        s1p = h2 >> shift_pair
        s2p = h3 >> shift_pair
        s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
        s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
        low_pair = in_block < 2
        sc_e = tl.where(low_pair, s0e & 0x3F, (s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32)
        mn_e = tl.where(low_pair, s1e & 0x3F, (s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
        sc_o = tl.where(low_pair, s0o & 0x3F, (s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32)
        mn_o = tl.where(low_pair, s1o & 0x3F, (s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
        q_idx = rows // 8 + block * 18 + 2 + in_block * 4
        ge = GROUP_OFF + p * 2
        go = ge + 1
        d_xe = tl.load(tle.gpu.local_ptr(d_lds, (ge,)))
        s_xe = tl.load(tle.gpu.local_ptr(s_lds, (ge,)))
        d_xo = tl.load(tle.gpu.local_ptr(d_lds, (go,)))
        s_xo = tl.load(tle.gpu.local_ptr(s_lds, (go,)))
        dot_e = tl.zeros((8, G), tl.int32)
        dot_o = tl.zeros((8, G), tl.int32)
        for half in tl.static_range(4):
            qw = tl.load(q64 + q_idx + half, cache_modifier=".cg")
            w0 = (qw & 0xFFFFFFFF).to(tl.uint32)
            w1 = (qw >> 32).to(tl.uint32)
            xe0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half,))), (8, G))
            xe1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half + 1,))), (8, G))
            xo0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half,))), (8, G))
            xo1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half + 1,))), (8, G))
            dot_e = _amd_dot4(w0 & 0x0F0F0F0F, xe0, dot_e)
            dot_e = _amd_dot4(w1 & 0x0F0F0F0F, xe1, dot_e)
            dot_o = _amd_dot4((w0 >> 4) & 0x0F0F0F0F, xo0, dot_o)
            dot_o = _amd_dot4((w1 >> 4) & 0x0F0F0F0F, xo1, dot_o)
        acc += (delta * sc_e * (dot_e.to(tl.float32) * d_xe) - dmin * mn_e * s_xe
                + delta * sc_o * (dot_o.to(tl.float32) * d_xo) - dmin * mn_o * s_xo)
    return tl.sum(acc, axis=1)


@triton.jit
def _load_u64_cg(base_ptr, byte_off):
    addr = base_ptr.to(tl.int64) + byte_off.to(tl.int64)
    return tl.load(addr.to(tl.pointer_type(tl.uint64)), cache_modifier=".cg")


@triton.jit
def _load_u32_align2(u16_ptr, byte_off):
    idx = (byte_off // 2).to(tl.int64)
    lo = tl.load(u16_ptr + idx, cache_modifier=".cg").to(tl.uint32)
    hi = tl.load(u16_ptr + idx + 1, cache_modifier=".cg").to(tl.uint32)
    return lo | (hi << 16)


@triton.jit
def _q6_k_q8_rows8(words_lds, d_lds, sum16_lds, weight, rows8, K: tl.constexpr, GROUP_OFF: tl.constexpr = 0):
    PAIRS: tl.constexpr = K // 64
    G: tl.constexpr = 16 if PAIRS >= 16 else PAIRS
    rows = rows8[:, None]
    pair = tl.arange(0, G)[None, :]
    u16 = weight.to(tl.pointer_type(tl.uint16))
    i8 = weight.to(tl.pointer_type(tl.int8))
    f16 = weight.to(tl.pointer_type(tl.float16))
    acc = tl.zeros((8, G), tl.float32)
    for pair0 in tl.range(0, PAIRS, G):
        p = pair0 + pair
        block = p // 4
        in_block = p % 4
        half = in_block // 2
        part = in_block % 2
        base = rows + block * 210
        d = tl.load(f16 + ((base + 208) // 2).to(tl.int64), cache_modifier=".cg").to(tl.float32)
        g_lo = GROUP_OFF + block * 8 + half * 4 + part
        g_hi = GROUP_OFF + block * 8 + half * 4 + 2 + part
        d_lo = tl.load(tle.gpu.local_ptr(d_lds, (g_lo,)))
        d_hi = tl.load(tle.gpu.local_ptr(d_lds, (g_hi,)))
        sc_base = base + 192 + half * 8 + part * 2
        sc_lo0 = tl.load(i8 + sc_base).to(tl.int32)
        sc_lo1 = tl.load(i8 + sc_base + 1).to(tl.int32)
        sc_hi0 = tl.load(i8 + sc_base + 4).to(tl.int32)
        sc_hi1 = tl.load(i8 + sc_base + 5).to(tl.int32)
        s16_lo0 = tl.load(tle.gpu.local_ptr(sum16_lds, (g_lo * 2,)))
        s16_lo1 = tl.load(tle.gpu.local_ptr(sum16_lds, (g_lo * 2 + 1,)))
        s16_hi0 = tl.load(tle.gpu.local_ptr(sum16_lds, (g_hi * 2,)))
        s16_hi1 = tl.load(tle.gpu.local_ptr(sum16_lds, (g_hi * 2 + 1,)))
        ql_base = base + half * 64 + part * 32
        qh_base = base + 128 + half * 32
        qh_sh_lo = part * 2
        qh_sh_hi = 4 + part * 2
        dot_lo0 = tl.zeros((8, G), tl.int32)
        dot_lo1 = tl.zeros((8, G), tl.int32)
        dot_hi0 = tl.zeros((8, G), tl.int32)
        dot_hi1 = tl.zeros((8, G), tl.int32)
        for w in tl.static_range(4):
            ql0 = _load_u32_align2(u16, ql_base + w * 4)
            qh0 = _load_u32_align2(u16, qh_base + w * 4)
            c_lo0 = (ql0 & 0x0F0F0F0F) | (((qh0 >> qh_sh_lo) & 0x03030303) << 4)
            c_hi0 = ((ql0 >> 4) & 0x0F0F0F0F) | (((qh0 >> qh_sh_hi) & 0x03030303) << 4)
            x_lo0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (g_lo * 8 + w,))), (8, G))
            x_hi0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (g_hi * 8 + w,))), (8, G))
            dot_lo0 = _amd_dot4(c_lo0, x_lo0, dot_lo0)
            dot_hi0 = _amd_dot4(c_hi0, x_hi0, dot_hi0)
            ql1 = _load_u32_align2(u16, ql_base + 16 + w * 4)
            qh1 = _load_u32_align2(u16, qh_base + 16 + w * 4)
            c_lo1 = (ql1 & 0x0F0F0F0F) | (((qh1 >> qh_sh_lo) & 0x03030303) << 4)
            c_hi1 = ((ql1 >> 4) & 0x0F0F0F0F) | (((qh1 >> qh_sh_hi) & 0x03030303) << 4)
            x_lo1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (g_lo * 8 + 4 + w,))), (8, G))
            x_hi1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (g_hi * 8 + 4 + w,))), (8, G))
            dot_lo1 = _amd_dot4(c_lo1, x_lo1, dot_lo1)
            dot_hi1 = _amd_dot4(c_hi1, x_hi1, dot_hi1)
        val_lo = ((dot_lo0 - 32 * s16_lo0) * sc_lo0 + (dot_lo1 - 32 * s16_lo1) * sc_lo1).to(tl.float32) * d_lo
        val_hi = ((dot_hi0 - 32 * s16_hi0) * sc_hi0 + (dot_hi1 - 32 * s16_hi1) * sc_hi1).to(tl.float32) * d_hi
        acc += d * (val_lo + val_hi)
    return tl.sum(acc, axis=1)


@triton.jit
def _q4_k_q8_rows4(words_lds, d_lds, s_lds, weight, rows4, K: tl.constexpr, GROUP_OFF: tl.constexpr = 0):
    PAIRS: tl.constexpr = K // 64
    G: tl.constexpr = 32 if PAIRS >= 32 else PAIRS
    rows = rows4[:, None]
    pair = tl.arange(0, G)[None, :]
    q64 = weight.to(tl.pointer_type(tl.uint64))
    w32 = weight.to(tl.pointer_type(tl.uint32))
    acc = tl.zeros((4, G), tl.float32)
    for pair0 in tl.range(0, PAIRS, G):
        p = pair0 + pair
        block = p // 4
        in_block = p % 4
        q_idx = (rows // 8 + block * 18 + 2 + in_block * 4).to(tl.int64)
        ge = GROUP_OFF + p * 2
        go = ge + 1
        dot_e = tl.zeros((4, G), tl.int32)
        dot_o = tl.zeros((4, G), tl.int32)
        for half in tl.static_range(4):
            qw = tl.load(q64 + q_idx + half, cache_modifier=".cg")
            w0 = (qw & 0xFFFFFFFF).to(tl.uint32)
            w1 = (qw >> 32).to(tl.uint32)
            xe0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half,))), (4, G))
            xe1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half + 1,))), (4, G))
            xo0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half,))), (4, G))
            xo1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half + 1,))), (4, G))
            dot_e = _amd_dot4(w0 & 0x0F0F0F0F, xe0, dot_e)
            dot_e = _amd_dot4(w1 & 0x0F0F0F0F, xe1, dot_e)
            dot_o = _amd_dot4((w0 >> 4) & 0x0F0F0F0F, xo0, dot_o)
            dot_o = _amd_dot4((w1 >> 4) & 0x0F0F0F0F, xo1, dot_o)
        h_idx = (rows // 4 + block * 36).to(tl.int64)
        h0 = tl.load(w32 + h_idx, cache_modifier=".cg")
        h1 = tl.load(w32 + h_idx + 1, cache_modifier=".cg")
        h2 = tl.load(w32 + h_idx + 2, cache_modifier=".cg")
        h3 = tl.load(w32 + h_idx + 3, cache_modifier=".cg")
        delta = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        dmin = (h0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        shift_pair = (in_block % 2) * 16
        s0p = h1 >> shift_pair
        s1p = h2 >> shift_pair
        s2p = h3 >> shift_pair
        s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
        s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
        low_pair = in_block < 2
        sc_e = tl.where(low_pair, s0e & 0x3F, (s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32)
        mn_e = tl.where(low_pair, s1e & 0x3F, (s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
        sc_o = tl.where(low_pair, s0o & 0x3F, (s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32)
        mn_o = tl.where(low_pair, s1o & 0x3F, (s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
        d_xe = tl.load(tle.gpu.local_ptr(d_lds, (ge,)))
        s_xe = tl.load(tle.gpu.local_ptr(s_lds, (ge,)))
        d_xo = tl.load(tle.gpu.local_ptr(d_lds, (go,)))
        s_xo = tl.load(tle.gpu.local_ptr(s_lds, (go,)))
        acc += (delta * sc_e * (dot_e.to(tl.float32) * d_xe) - dmin * mn_e * s_xe
                + delta * sc_o * (dot_o.to(tl.float32) * d_xo) - dmin * mn_o * s_xo)
    return tl.sum(acc, axis=1)


@triton.jit
def _q4_k_q8_gate_up_rows4(words_lds, d_lds, s_lds, gate_w, up_w, rows4, K: tl.constexpr, GROUP_OFF: tl.constexpr = 0):
    """Fused Q4_K gate + up dot of 4 rows: reads LDS once and overlaps gate/up global_load_b128."""
    PAIRS: tl.constexpr = K // 64
    G: tl.constexpr = 32 if PAIRS >= 32 else PAIRS
    rows = rows4[:, None]
    pair = tl.arange(0, G)[None, :]
    gq64 = gate_w.to(tl.pointer_type(tl.uint64))
    gw32 = gate_w.to(tl.pointer_type(tl.uint32))
    uq64 = up_w.to(tl.pointer_type(tl.uint64))
    uw32 = up_w.to(tl.pointer_type(tl.uint32))
    acc_g = tl.zeros((4, G), tl.float32)
    acc_u = tl.zeros((4, G), tl.float32)
    for pair0 in tl.range(0, PAIRS, G):
        p = pair0 + pair
        block = p // 4
        in_block = p % 4
        q_idx = (rows // 8 + block * 18 + 2 + in_block * 4).to(tl.int64)
        ge = GROUP_OFF + p * 2
        go = ge + 1
        dge = tl.zeros((4, G), tl.int32)
        dgo = tl.zeros((4, G), tl.int32)
        due = tl.zeros((4, G), tl.int32)
        duo = tl.zeros((4, G), tl.int32)
        for half in tl.static_range(4):
            qwg = tl.load(gq64 + q_idx + half, cache_modifier=".cg")
            qwu = tl.load(uq64 + q_idx + half, cache_modifier=".cg")
            xe0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half,))), (4, G))
            xe1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half + 1,))), (4, G))
            xo0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half,))), (4, G))
            xo1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half + 1,))), (4, G))
            wg0 = (qwg & 0xFFFFFFFF).to(tl.uint32)
            wg1 = (qwg >> 32).to(tl.uint32)
            dge = _amd_dot4(wg0 & 0x0F0F0F0F, xe0, dge)
            dge = _amd_dot4(wg1 & 0x0F0F0F0F, xe1, dge)
            dgo = _amd_dot4((wg0 >> 4) & 0x0F0F0F0F, xo0, dgo)
            dgo = _amd_dot4((wg1 >> 4) & 0x0F0F0F0F, xo1, dgo)
            wu0 = (qwu & 0xFFFFFFFF).to(tl.uint32)
            wu1 = (qwu >> 32).to(tl.uint32)
            due = _amd_dot4(wu0 & 0x0F0F0F0F, xe0, due)
            due = _amd_dot4(wu1 & 0x0F0F0F0F, xe1, due)
            duo = _amd_dot4((wu0 >> 4) & 0x0F0F0F0F, xo0, duo)
            duo = _amd_dot4((wu1 >> 4) & 0x0F0F0F0F, xo1, duo)
        h_idx = (rows // 4 + block * 36).to(tl.int64)
        gh0 = tl.load(gw32 + h_idx, cache_modifier=".cg")
        gh1 = tl.load(gw32 + h_idx + 1, cache_modifier=".cg")
        gh2 = tl.load(gw32 + h_idx + 2, cache_modifier=".cg")
        gh3 = tl.load(gw32 + h_idx + 3, cache_modifier=".cg")
        uh0 = tl.load(uw32 + h_idx, cache_modifier=".cg")
        uh1 = tl.load(uw32 + h_idx + 1, cache_modifier=".cg")
        uh2 = tl.load(uw32 + h_idx + 2, cache_modifier=".cg")
        uh3 = tl.load(uw32 + h_idx + 3, cache_modifier=".cg")
        d_xe = tl.load(tle.gpu.local_ptr(d_lds, (ge,)))
        s_xe = tl.load(tle.gpu.local_ptr(s_lds, (ge,)))
        d_xo = tl.load(tle.gpu.local_ptr(d_lds, (go,)))
        s_xo = tl.load(tle.gpu.local_ptr(s_lds, (go,)))
        shift_pair = (in_block % 2) * 16
        low_pair = in_block < 2
        g_delta = (gh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        g_dmin = (gh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        gs0p, gs1p, gs2p = gh1 >> shift_pair, gh2 >> shift_pair, gh3 >> shift_pair
        gs0e, gs1e, gs2e = gs0p & 0xFF, gs1p & 0xFF, gs2p & 0xFF
        gs0o, gs1o, gs2o = (gs0p >> 8) & 0xFF, (gs1p >> 8) & 0xFF, (gs2p >> 8) & 0xFF
        gsc_e = tl.where(low_pair, gs0e & 0x3F, (gs2e & 0xF) | ((gs0e >> 2) & 0x30)).to(tl.float32)
        gmn_e = tl.where(low_pair, gs1e & 0x3F, (gs2e >> 4) | ((gs1e >> 2) & 0x30)).to(tl.float32)
        gsc_o = tl.where(low_pair, gs0o & 0x3F, (gs2o & 0xF) | ((gs0o >> 2) & 0x30)).to(tl.float32)
        gmn_o = tl.where(low_pair, gs1o & 0x3F, (gs2o >> 4) | ((gs1o >> 2) & 0x30)).to(tl.float32)
        acc_g += (g_delta * gsc_e * (dge.to(tl.float32) * d_xe) - g_dmin * gmn_e * s_xe
                  + g_delta * gsc_o * (dgo.to(tl.float32) * d_xo) - g_dmin * gmn_o * s_xo)
        u_delta = (uh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        u_dmin = (uh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        us0p, us1p, us2p = uh1 >> shift_pair, uh2 >> shift_pair, uh3 >> shift_pair
        us0e, us1e, us2e = us0p & 0xFF, us1p & 0xFF, us2p & 0xFF
        us0o, us1o, us2o = (us0p >> 8) & 0xFF, (us1p >> 8) & 0xFF, (us2p >> 8) & 0xFF
        usc_e = tl.where(low_pair, us0e & 0x3F, (us2e & 0xF) | ((us0e >> 2) & 0x30)).to(tl.float32)
        umn_e = tl.where(low_pair, us1e & 0x3F, (us2e >> 4) | ((us1e >> 2) & 0x30)).to(tl.float32)
        usc_o = tl.where(low_pair, us0o & 0x3F, (us2o & 0xF) | ((us0o >> 2) & 0x30)).to(tl.float32)
        umn_o = tl.where(low_pair, us1o & 0x3F, (us2o >> 4) | ((us1o >> 2) & 0x30)).to(tl.float32)
        acc_u += (u_delta * usc_e * (due.to(tl.float32) * d_xe) - u_dmin * umn_e * s_xe
                  + u_delta * usc_o * (duo.to(tl.float32) * d_xo) - u_dmin * umn_o * s_xo)
    return tl.sum(acc_g, axis=1), tl.sum(acc_u, axis=1)


@triton.jit
def _q4_k_q8_rows16_2rt(words_lds, d_lds, s_lds, weight, rows16, g_offs16, K: tl.constexpr):
    """2 routes x 8 rows x 8 pairs = 128 threads (100% SIMD utilization for K=512)."""
    PAIRS: tl.constexpr = K // 64
    rows = rows16[:, None]
    pair = tl.arange(0, PAIRS)[None, :]
    q64 = weight.to(tl.pointer_type(tl.uint64))
    w32 = weight.to(tl.pointer_type(tl.uint32))
    block = pair // 4
    in_block = pair % 4
    q_idx = (rows // 8 + block * 18 + 2 + in_block * 4).to(tl.int64)
    ge = g_offs16[:, None] + pair * 2
    go = ge + 1
    dot_e = tl.zeros((16, PAIRS), tl.int32)
    dot_o = tl.zeros((16, PAIRS), tl.int32)
    for half in tl.static_range(4):
        qw = tl.load(q64 + q_idx + half, cache_modifier=".cg")
        w0 = (qw & 0xFFFFFFFF).to(tl.uint32)
        dot_e = _amd_dot4(w0 & 0x0F0F0F0F, tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half,))), dot_e)
        dot_o = _amd_dot4((w0 >> 4) & 0x0F0F0F0F, tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half,))), dot_o)
        w1 = (qw >> 32).to(tl.uint32)
        dot_e = _amd_dot4(w1 & 0x0F0F0F0F, tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half + 1,))), dot_e)
        dot_o = _amd_dot4((w1 >> 4) & 0x0F0F0F0F, tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half + 1,))), dot_o)
    h_idx = (rows // 4 + block * 36).to(tl.int64)
    h0 = tl.load(w32 + h_idx, cache_modifier=".cg")
    h1 = tl.load(w32 + h_idx + 1, cache_modifier=".cg")
    h2 = tl.load(w32 + h_idx + 2, cache_modifier=".cg")
    h3 = tl.load(w32 + h_idx + 3, cache_modifier=".cg")
    delta = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    dmin = (h0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    shift_pair = (in_block % 2) * 16
    s0p = h1 >> shift_pair
    s1p = h2 >> shift_pair
    s2p = h3 >> shift_pair
    s0e, s1e, s2e = s0p & 0xFF, s1p & 0xFF, s2p & 0xFF
    s0o, s1o, s2o = (s0p >> 8) & 0xFF, (s1p >> 8) & 0xFF, (s2p >> 8) & 0xFF
    low_pair = in_block < 2
    sc_e = tl.where(low_pair, s0e & 0x3F, (s2e & 0xF) | ((s0e >> 2) & 0x30)).to(tl.float32)
    mn_e = tl.where(low_pair, s1e & 0x3F, (s2e >> 4) | ((s1e >> 2) & 0x30)).to(tl.float32)
    sc_o = tl.where(low_pair, s0o & 0x3F, (s2o & 0xF) | ((s0o >> 2) & 0x30)).to(tl.float32)
    mn_o = tl.where(low_pair, s1o & 0x3F, (s2o >> 4) | ((s1o >> 2) & 0x30)).to(tl.float32)
    d_xe = tl.load(tle.gpu.local_ptr(d_lds, (ge,)))
    s_xe = tl.load(tle.gpu.local_ptr(s_lds, (ge,)))
    d_xo = tl.load(tle.gpu.local_ptr(d_lds, (go,)))
    s_xo = tl.load(tle.gpu.local_ptr(s_lds, (go,)))
    acc = (delta * sc_e * (dot_e.to(tl.float32) * d_xe) - dmin * mn_e * s_xe
           + delta * sc_o * (dot_o.to(tl.float32) * d_xo) - dmin * mn_o * s_xo)
    return tl.sum(acc, axis=1)


@triton.jit
def _q6_k_q8_rows16_2rt(words_lds, d_lds, sum16_lds, weight, rows16, g_offs16, K: tl.constexpr):
    """2 routes x 8 rows x 8 pairs = 128 threads (100% SIMD utilization for K=512)."""
    PAIRS: tl.constexpr = K // 64
    rows = rows16[:, None]
    pair = tl.arange(0, PAIRS)[None, :]
    u16 = weight.to(tl.pointer_type(tl.uint16))
    i8 = weight.to(tl.pointer_type(tl.int8))
    f16 = weight.to(tl.pointer_type(tl.float16))
    block = pair // 4
    in_block = pair % 4
    half = in_block // 2
    part = in_block % 2
    base = rows + block * 210
    g_lo = g_offs16[:, None] + block * 8 + half * 4 + part
    qh_sh_lo = part * 2
    ql0_p = (weight.to(tl.int64) + (base + half * 64 + part * 32).to(tl.int64)).to(tl.pointer_type(tl.uint64))
    qh0_p = (weight.to(tl.int64) + (base + 128 + half * 32).to(tl.int64)).to(tl.pointer_type(tl.uint64))
    ql0 = tl.load(ql0_p, cache_modifier=".cg")
    ql1 = tl.load(ql0_p + 1, cache_modifier=".cg")
    qh0 = tl.load(qh0_p, cache_modifier=".cg")
    qh1 = tl.load(qh0_p + 1, cache_modifier=".cg")
    ql2 = tl.load(ql0_p + 2, cache_modifier=".cg")
    ql3 = tl.load(ql0_p + 3, cache_modifier=".cg")
    qh2 = tl.load(qh0_p + 2, cache_modifier=".cg")
    qh3 = tl.load(qh0_p + 3, cache_modifier=".cg")
    sc_u16_base = ((base + 192 + half * 8 + part * 2) // 2).to(tl.int64)
    sc_lo_pair = tl.load(u16 + sc_u16_base, cache_modifier=".cg").to(tl.int32)
    sc_hi_pair = tl.load(u16 + sc_u16_base + 2, cache_modifier=".cg").to(tl.int32)
    d = tl.load(f16 + ((base + 208) // 2).to(tl.int64), cache_modifier=".cg").to(tl.float32)
    dot_lo = tl.zeros((16, PAIRS), tl.int32)
    dot_hi = tl.zeros((16, PAIRS), tl.int32)
    for sub in tl.static_range(2):
        ql_w = ((ql0 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        qh_w = ((qh0 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        c_lo = (ql_w & 0x0F0F0F0F) | (((qh_w >> qh_sh_lo) & 0x03030303) << 4)
        c_hi = ((ql_w >> 4) & 0x0F0F0F0F) | (((qh_w >> (qh_sh_lo + 4)) & 0x03030303) << 4)
        dot_lo = _amd_dot4(c_lo, tl.load(tle.gpu.local_ptr(words_lds, (g_lo * 8 + sub,))), dot_lo)
        dot_hi = _amd_dot4(c_hi, tl.load(tle.gpu.local_ptr(words_lds, ((g_lo + 2) * 8 + sub,))), dot_hi)
    for sub in tl.static_range(2):
        ql_w = ((ql1 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        qh_w = ((qh1 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        c_lo = (ql_w & 0x0F0F0F0F) | (((qh_w >> qh_sh_lo) & 0x03030303) << 4)
        c_hi = ((ql_w >> 4) & 0x0F0F0F0F) | (((qh_w >> (qh_sh_lo + 4)) & 0x03030303) << 4)
        dot_lo = _amd_dot4(c_lo, tl.load(tle.gpu.local_ptr(words_lds, (g_lo * 8 + 2 + sub,))), dot_lo)
        dot_hi = _amd_dot4(c_hi, tl.load(tle.gpu.local_ptr(words_lds, ((g_lo + 2) * 8 + 2 + sub,))), dot_hi)
    sc_lo0 = (sc_lo_pair << 24) >> 24
    sc_hi0 = (sc_hi_pair << 24) >> 24
    s16_lo0 = tl.load(tle.gpu.local_ptr(sum16_lds, (g_lo * 2,)))
    s16_hi0 = tl.load(tle.gpu.local_ptr(sum16_lds, ((g_lo + 2) * 2,)))
    part_lo = (dot_lo - 32 * s16_lo0) * sc_lo0
    part_hi = (dot_hi - 32 * s16_hi0) * sc_hi0
    dot_lo = tl.zeros((16, PAIRS), tl.int32)
    dot_hi = tl.zeros((16, PAIRS), tl.int32)
    for sub in tl.static_range(2):
        ql_w = ((ql2 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        qh_w = ((qh2 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        c_lo = (ql_w & 0x0F0F0F0F) | (((qh_w >> qh_sh_lo) & 0x03030303) << 4)
        c_hi = ((ql_w >> 4) & 0x0F0F0F0F) | (((qh_w >> (qh_sh_lo + 4)) & 0x03030303) << 4)
        dot_lo = _amd_dot4(c_lo, tl.load(tle.gpu.local_ptr(words_lds, (g_lo * 8 + 4 + sub,))), dot_lo)
        dot_hi = _amd_dot4(c_hi, tl.load(tle.gpu.local_ptr(words_lds, ((g_lo + 2) * 8 + 4 + sub,))), dot_hi)
    for sub in tl.static_range(2):
        ql_w = ((ql3 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        qh_w = ((qh3 >> (32 * sub)) & 0xFFFFFFFF).to(tl.uint32)
        c_lo = (ql_w & 0x0F0F0F0F) | (((qh_w >> qh_sh_lo) & 0x03030303) << 4)
        c_hi = ((ql_w >> 4) & 0x0F0F0F0F) | (((qh_w >> (qh_sh_lo + 4)) & 0x03030303) << 4)
        dot_lo = _amd_dot4(c_lo, tl.load(tle.gpu.local_ptr(words_lds, (g_lo * 8 + 6 + sub,))), dot_lo)
        dot_hi = _amd_dot4(c_hi, tl.load(tle.gpu.local_ptr(words_lds, ((g_lo + 2) * 8 + 6 + sub,))), dot_hi)
    sc_lo1 = (sc_lo_pair << 16) >> 24
    sc_hi1 = (sc_hi_pair << 16) >> 24
    s16_lo1 = tl.load(tle.gpu.local_ptr(sum16_lds, (g_lo * 2 + 1,)))
    s16_hi1 = tl.load(tle.gpu.local_ptr(sum16_lds, ((g_lo + 2) * 2 + 1,)))
    d_lo = tl.load(tle.gpu.local_ptr(d_lds, (g_lo,)))
    d_hi = tl.load(tle.gpu.local_ptr(d_lds, (g_lo + 2,)))
    val_lo = (part_lo + (dot_lo - 32 * s16_lo1) * sc_lo1).to(tl.float32) * d_lo
    val_hi = (part_hi + (dot_hi - 32 * s16_hi1) * sc_hi1).to(tl.float32) * d_hi
    return tl.sum(d * (val_lo + val_hi), axis=1)


@triton.jit
def routed_gate_up_amd_q4_k(value, ids, gate_bank, up_bank, result,
                            K: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    ROW_BYTES: tl.constexpr = (K // 256) * 144
    TILES_PER_ROUTE: tl.constexpr = N // TILE
    task = tl.program_id(0)
    route = task // TILES_PER_ROUTE
    row_base = (task % TILES_PER_ROUTE) * TILE
    expert = tl.load(ids + route).to(tl.int64)
    words_lds = tle.gpu.alloc([K // 4], tl.int32, nv_mma_shared_layout=False)
    d_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    s_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    _q8_quant_q4_lds(value, words_lds, d_lds, s_lds, K, 0)
    tl.debug_barrier()
    expert_off = expert * N * ROW_BYTES
    for sub in tl.static_range(0, TILE, 8):
        r = row_base + sub + tl.arange(0, 8)
        rows8 = expert_off + r.to(tl.int64) * ROW_BYTES
        vg = _q4_k_q8_rows8(words_lds, d_lds, s_lds, gate_bank, rows8, K, 0)
        vu = _q4_k_q8_rows8(words_lds, d_lds, s_lds, up_bank, rows8, K, 0)
        tl.store(result + route * N + r, (vg / (1.0 + libdevice.exp(-vg))) * vu)


@triton.jit
def routed_down_amd(value, ids, down_bank, scores, result,
                    K: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr,
                    ROUTES: tl.constexpr, IS_Q6: tl.constexpr):
    BLOCK_BYTES: tl.constexpr = 210 if IS_Q6 else 144
    ROW_BYTES: tl.constexpr = (K // 256) * BLOCK_BYTES
    GROUPS_PER_ROUTE: tl.constexpr = K // 32
    row_base = tl.program_id(0) * TILE
    words_lds = tle.gpu.alloc([ROUTES * (K // 4)], tl.int32, nv_mma_shared_layout=False)
    d_lds = tle.gpu.alloc([ROUTES * GROUPS_PER_ROUTE], tl.float32, nv_mma_shared_layout=False)
    if IS_Q6:
        aux_lds = tle.gpu.alloc([ROUTES * (K // 16)], tl.int32, nv_mma_shared_layout=False)
        _q8_quant_q6_lds(value, words_lds, d_lds, aux_lds, ROUTES * K, 0)
    else:
        aux_lds = tle.gpu.alloc([ROUTES * GROUPS_PER_ROUTE], tl.float32, nv_mma_shared_layout=False)
        _q8_quant_q4_lds(value, words_lds, d_lds, aux_lds, ROUTES * K, 0)
    tl.debug_barrier()
    if K == 512 and ROUTES % 2 == 0:
        for sub in tl.static_range(0, TILE, 8):
            r = row_base + sub + tl.arange(0, 8)
            idx16 = tl.arange(0, 16)
            is_hi = idx16 >= 8
            r16 = row_base + sub + (idx16 % 8)
            total = tl.zeros((8,), tl.float32)
            for rt0 in tl.range(0, ROUTES, 2):
                e0 = tl.load(ids + rt0).to(tl.int64)
                e1 = tl.load(ids + rt0 + 1).to(tl.int64)
                s0 = tl.load(scores + rt0).to(tl.float32)
                s1 = tl.load(scores + rt0 + 1).to(tl.float32)
                e16 = tl.where(is_hi, e1, e0)
                rows16 = (e16 * N + r16.to(tl.int64)) * ROW_BYTES
                g_offs16 = tl.where(is_hi, (rt0 + 1) * GROUPS_PER_ROUTE, rt0 * GROUPS_PER_ROUTE)
                if IS_Q6:
                    v16 = _q6_k_q8_rows16_2rt(words_lds, d_lds, aux_lds, down_bank, rows16, g_offs16, K)
                else:
                    v16 = _q4_k_q8_rows16_2rt(words_lds, d_lds, aux_lds, down_bank, rows16, g_offs16, K)
                v0, v1 = tl.split(tl.permute(tl.reshape(v16, (2, 8)), (1, 0)))
                total += v0 * s0 + v1 * s1
            tl.store(result + r, total)
    else:
        for sub in tl.static_range(0, TILE, 8):
            r = row_base + sub + tl.arange(0, 8)
            total = tl.zeros((8,), tl.float32)
            for rt in tl.static_range(ROUTES):
                expert = tl.load(ids + rt).to(tl.int64)
                score = tl.load(scores + rt).to(tl.float32)
                rows8 = (expert * N + r.to(tl.int64)) * ROW_BYTES
                if IS_Q6:
                    v = _q6_k_q8_rows8(words_lds, d_lds, aux_lds, down_bank, rows8, K, rt * GROUPS_PER_ROUTE)
                else:
                    v = _q4_k_q8_rows8(words_lds, d_lds, aux_lds, down_bank, rows8, K, rt * GROUPS_PER_ROUTE)
                total += v * score
            tl.store(result + r, total)


@triton.jit
def routed_gate_up_amd_q4_k_coop(value, ids, gate_bank, up_bank, result,
                                 K: tl.constexpr, N: tl.constexpr, ROUTES: tl.constexpr,
                                 shard_index, grid_size):
    ROW_BYTES: tl.constexpr = (K // 256) * 144
    TILES_PER_ROUTE: tl.constexpr = N // 4
    TOTAL_TASKS: tl.constexpr = ROUTES * TILES_PER_ROUTE
    words_lds = tle.gpu.alloc([K // 4], tl.int32, nv_mma_shared_layout=False)
    d_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    s_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    _q8_quant_q4_lds(value, words_lds, d_lds, s_lds, K, 0)
    tl.debug_barrier()
    p = shard_index.to(tl.int32)
    sb = (p // 20) * 4 + tl.minimum(p % 20, 4)
    fb = p - sb
    use_lb = (grid_size == 64) & (TOTAL_TASKS == 1024)
    t_start = tl.where(use_lb, sb * 12 + fb * 17 + tl.minimum(fb, 16), p)
    t_count = tl.where(use_lb, tl.where((p % 20) < 4, 12, 17 + (fb < 16).to(tl.int32)), (TOTAL_TASKS - p + grid_size - 1) // grid_size)
    t_step = tl.where(use_lb, 1, grid_size)
    route0 = t_start // TILES_PER_ROUTE
    e0_off = tl.load(ids + route0).to(tl.int64) * N * ROW_BYTES
    e1_off = tl.load(ids + tl.minimum(route0 + 1, ROUTES - 1)).to(tl.int64) * N * ROW_BYTES
    for ti in tl.range(0, t_count, num_stages=1, loop_unroll_factor=1):
        task = t_start + ti * t_step
        route = task // TILES_PER_ROUTE
        row_base = (task % TILES_PER_ROUTE) * 4
        expert_off = tl.where(use_lb, tl.where(route == route0, e0_off, e1_off), tl.load(ids + route).to(tl.int64) * N * ROW_BYTES)
        r = row_base + tl.arange(0, 4)
        rows4 = expert_off + r.to(tl.int64) * ROW_BYTES
        vg, vu = _q4_k_q8_gate_up_rows4(words_lds, d_lds, s_lds, gate_bank, up_bank, rows4, K, 0)
        tl.store(result + route * N + r, (vg / (1.0 + libdevice.exp(-vg))) * vu)


@triton.jit
def routed_gate_up_amd_q4_k_coop_fused_route(
    value, logits_src, scores_out, ids_out, gate_bank, up_bank, result,
    K: tl.constexpr, N: tl.constexpr, ROUTES: tl.constexpr,
    shard_index, grid_size, USE_SIGMOID: tl.constexpr, NORMALIZE: tl.constexpr, SCALING: tl.constexpr,
):
    """Fused staged_routing (tl.sort 256) + cooperative 20-WGP LB Q4_K gate_up (zero barrier between routing and MoE)."""
    ROW_BYTES: tl.constexpr = (K // 256) * 144
    TILES_PER_ROUTE: tl.constexpr = N // 4
    TOTAL_TASKS: tl.constexpr = ROUTES * TILES_PER_ROUTE
    # 1. Fast 256-expert routing in registers/LDS (all 64 CTAs compute identical top-8; CTA 0 writes to workspace)
    r_offs = tl.arange(0, 256)
    r_vals = tl.load(logits_src + r_offs).to(tl.float32)
    if USE_SIGMOID:
        r_probs = tl.sigmoid(r_vals)
    else:
        r_num = tl.exp(r_vals - tl.max(r_vals, 0))
        r_probs = r_num / tl.sum(r_num, 0)
    r_code = (r_probs.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | (255 - r_offs).to(tl.uint64)
    r_sorted = tl.sort(r_code, descending=True)
    top_lds = tle.gpu.alloc([256], tl.uint64, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(top_lds, (r_offs,)), r_sorted)
    tl.debug_barrier()
    sel8 = tl.arange(0, 8)
    top8 = tl.load(tle.gpu.local_ptr(top_lds, (sel8,)))
    sel_vals = ((top8 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    sel_ids = (255 - (top8 & 0xFFFFFFFF)).to(tl.int64)
    if NORMALIZE:
        sel_w = sel_vals / tl.sum(sel_vals, 0) * SCALING
    else:
        sel_w = sel_vals * SCALING
    if shard_index == 0:
        tl.store(scores_out + sel8, sel_w)
        tl.store(ids_out + sel8, sel_ids)
    # Reuse top_lds lower slots for fast scalar expert-id lookup
    ids_lds = tle.gpu.alloc([8], tl.int64, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(ids_lds, (sel8,)), sel_ids)
    # 2. Quantize x[K] into LDS once
    words_lds = tle.gpu.alloc([K // 4], tl.int32, nv_mma_shared_layout=False)
    d_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    s_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    _q8_quant_q4_lds(value, words_lds, d_lds, s_lds, K, 0)
    tl.debug_barrier()
    # 3. 20-WGP LB gate_up with hoisted expert IDs & hoisted LDS scales
    p = shard_index.to(tl.int32)
    sb = (p // 20) * 4 + tl.minimum(p % 20, 4)
    fb = p - sb
    use_lb = (grid_size == 64) & (TOTAL_TASKS == 1024)
    t_start = tl.where(use_lb, sb * 12 + fb * 17 + tl.minimum(fb, 16), p)
    t_count = tl.where(use_lb, tl.where((p % 20) < 4, 12, 17 + (fb < 16).to(tl.int32)), (TOTAL_TASKS - p + grid_size - 1) // grid_size)
    t_step = tl.where(use_lb, 1, grid_size)
    route0 = t_start // TILES_PER_ROUTE
    e0_off = tl.load(tle.gpu.local_ptr(ids_lds, (route0,))) * N * ROW_BYTES
    e1_off = tl.load(tle.gpu.local_ptr(ids_lds, (tl.minimum(route0 + 1, ROUTES - 1),))) * N * ROW_BYTES
    for ti in tl.range(0, t_count, num_stages=1, loop_unroll_factor=1):
        task = t_start + ti * t_step
        route = task // TILES_PER_ROUTE
        row_base = (task % TILES_PER_ROUTE) * 4
        expert_off = tl.where(use_lb, tl.where(route == route0, e0_off, e1_off), tl.load(tle.gpu.local_ptr(ids_lds, (route,))) * N * ROW_BYTES)
        r = row_base + tl.arange(0, 4)
        rows4 = expert_off + r.to(tl.int64) * ROW_BYTES
        vg, vu = _q4_k_q8_gate_up_rows4(words_lds, d_lds, s_lds, gate_bank, up_bank, rows4, K, 0)
        tl.store(result + route * N + r, (vg / (1.0 + libdevice.exp(-vg))) * vu)


@triton.jit
def _q4_k_q8_gate_up_rows4_k2048_hoisted(words_lds, d_xe, s_xe, d_xo, s_xo, gate_w, up_w, rows4):
    """Fused Q4_K gate+up dot of 4 rows for K=2048 with hoisted LDS scales."""
    rows = rows4[:, None]
    pair = tl.arange(0, 32)[None, :]
    gq64 = gate_w.to(tl.pointer_type(tl.uint64))
    gw32 = gate_w.to(tl.pointer_type(tl.uint32))
    uq64 = up_w.to(tl.pointer_type(tl.uint64))
    uw32 = up_w.to(tl.pointer_type(tl.uint32))
    block = pair // 4
    in_block = pair % 4
    q_idx = (rows // 8 + block * 18 + 2 + in_block * 4).to(tl.int64)
    ge = pair * 2
    go = ge + 1
    dge = tl.zeros((4, 32), tl.int32)
    dgo = tl.zeros((4, 32), tl.int32)
    due = tl.zeros((4, 32), tl.int32)
    duo = tl.zeros((4, 32), tl.int32)
    for half in tl.static_range(4):
        qwg = tl.load(gq64 + q_idx + half, cache_modifier=".cg")
        qwu = tl.load(uq64 + q_idx + half, cache_modifier=".cg")
        xe0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half,))), (4, 32))
        xe1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (ge * 8 + 2 * half + 1,))), (4, 32))
        xo0 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half,))), (4, 32))
        xo1 = tl.broadcast_to(tl.load(tle.gpu.local_ptr(words_lds, (go * 8 + 2 * half + 1,))), (4, 32))
        wg0 = (qwg & 0xFFFFFFFF).to(tl.uint32)
        wg1 = (qwg >> 32).to(tl.uint32)
        dge = _amd_dot4(wg0 & 0x0F0F0F0F, xe0, dge)
        dge = _amd_dot4(wg1 & 0x0F0F0F0F, xe1, dge)
        dgo = _amd_dot4((wg0 >> 4) & 0x0F0F0F0F, xo0, dgo)
        dgo = _amd_dot4((wg1 >> 4) & 0x0F0F0F0F, xo1, dgo)
        wu0 = (qwu & 0xFFFFFFFF).to(tl.uint32)
        wu1 = (qwu >> 32).to(tl.uint32)
        due = _amd_dot4(wu0 & 0x0F0F0F0F, xe0, due)
        due = _amd_dot4(wu1 & 0x0F0F0F0F, xe1, due)
        duo = _amd_dot4((wu0 >> 4) & 0x0F0F0F0F, xo0, duo)
        duo = _amd_dot4((wu1 >> 4) & 0x0F0F0F0F, xo1, duo)
    h_idx = (rows // 4 + block * 36).to(tl.int64)
    gh0 = tl.load(gw32 + h_idx, cache_modifier=".cg")
    gh1 = tl.load(gw32 + h_idx + 1, cache_modifier=".cg")
    gh2 = tl.load(gw32 + h_idx + 2, cache_modifier=".cg")
    gh3 = tl.load(gw32 + h_idx + 3, cache_modifier=".cg")
    uh0 = tl.load(uw32 + h_idx, cache_modifier=".cg")
    uh1 = tl.load(uw32 + h_idx + 1, cache_modifier=".cg")
    uh2 = tl.load(uw32 + h_idx + 2, cache_modifier=".cg")
    uh3 = tl.load(uw32 + h_idx + 3, cache_modifier=".cg")
    shift_pair = (in_block % 2) * 16
    low_pair = in_block < 2
    g_delta = (gh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    g_dmin = (gh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    gs0p, gs1p, gs2p = gh1 >> shift_pair, gh2 >> shift_pair, gh3 >> shift_pair
    gs0e, gs1e, gs2e = gs0p & 0xFF, gs1p & 0xFF, gs2p & 0xFF
    gs0o, gs1o, gs2o = (gs0p >> 8) & 0xFF, (gs1p >> 8) & 0xFF, (gs2p >> 8) & 0xFF
    gsc_e = tl.where(low_pair, gs0e & 0x3F, (gs2e & 0xF) | ((gs0e >> 2) & 0x30)).to(tl.float32)
    gmn_e = tl.where(low_pair, gs1e & 0x3F, (gs2e >> 4) | ((gs1e >> 2) & 0x30)).to(tl.float32)
    gsc_o = tl.where(low_pair, gs0o & 0x3F, (gs2o & 0xF) | ((gs0o >> 2) & 0x30)).to(tl.float32)
    gmn_o = tl.where(low_pair, gs1o & 0x3F, (gs2o >> 4) | ((gs1o >> 2) & 0x30)).to(tl.float32)
    acc_g = (g_delta * gsc_e * (dge.to(tl.float32) * d_xe) - g_dmin * gmn_e * s_xe
             + g_delta * gsc_o * (dgo.to(tl.float32) * d_xo) - g_dmin * gmn_o * s_xo)
    u_delta = (uh0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    u_dmin = (uh0 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    us0p, us1p, us2p = uh1 >> shift_pair, uh2 >> shift_pair, uh3 >> shift_pair
    us0e, us1e, us2e = us0p & 0xFF, us1p & 0xFF, us2p & 0xFF
    us0o, us1o, us2o = (us0p >> 8) & 0xFF, (us1p >> 8) & 0xFF, (us2p >> 8) & 0xFF
    usc_e = tl.where(low_pair, us0e & 0x3F, (us2e & 0xF) | ((us0e >> 2) & 0x30)).to(tl.float32)
    umn_e = tl.where(low_pair, us1e & 0x3F, (us2e >> 4) | ((us1e >> 2) & 0x30)).to(tl.float32)
    usc_o = tl.where(low_pair, us0o & 0x3F, (us2o & 0xF) | ((us0o >> 2) & 0x30)).to(tl.float32)
    umn_o = tl.where(low_pair, us1o & 0x3F, (us2o >> 4) | ((us1o >> 2) & 0x30)).to(tl.float32)
    acc_u = (u_delta * usc_e * (due.to(tl.float32) * d_xe) - u_dmin * umn_e * s_xe
             + u_delta * usc_o * (duo.to(tl.float32) * d_xo) - u_dmin * umn_o * s_xo)
    return tl.sum(acc_g, axis=1), tl.sum(acc_u, axis=1)


@triton.jit
def routed_gate_up_amd_q4_k_coop_fused_route_shared(
    value, logits_src, scores_out, ids_out, gate_bank, up_bank, result,
    shared_gate_w, shared_up_w, shared_out,
    K: tl.constexpr, N: tl.constexpr, ROUTES: tl.constexpr,
    shard_index, grid_size, USE_SIGMOID: tl.constexpr, NORMALIZE: tl.constexpr, SCALING: tl.constexpr,
):
    """Fused routing + routed gate_up + shared gate_up_silu (reuses Q8 LDS & hoisted scales)."""
    ROW_BYTES: tl.constexpr = (K // 256) * 144
    TILES_PER_ROUTE: tl.constexpr = N // 4
    TOTAL_TASKS: tl.constexpr = ROUTES * TILES_PER_ROUTE
    # 1. Fast 256-expert routing
    r_offs = tl.arange(0, 256)
    r_vals = tl.load(logits_src + r_offs).to(tl.float32)
    if USE_SIGMOID:
        r_probs = tl.sigmoid(r_vals)
    else:
        r_num = tl.exp(r_vals - tl.max(r_vals, 0))
        r_probs = r_num / tl.sum(r_num, 0)
    r_code = (r_probs.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | (255 - r_offs).to(tl.uint64)
    r_sorted = tl.sort(r_code, descending=True)
    top_lds = tle.gpu.alloc([256], tl.uint64, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(top_lds, (r_offs,)), r_sorted)
    tl.debug_barrier()
    sel8 = tl.arange(0, 8)
    top8 = tl.load(tle.gpu.local_ptr(top_lds, (sel8,)))
    sel_vals = ((top8 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    sel_ids = (255 - (top8 & 0xFFFFFFFF)).to(tl.int64)
    if NORMALIZE:
        sel_w = sel_vals / tl.sum(sel_vals, 0) * SCALING
    else:
        sel_w = sel_vals * SCALING
    if shard_index == 0:
        tl.store(scores_out + sel8, sel_w)
        tl.store(ids_out + sel8, sel_ids)
    ids_lds = tle.gpu.alloc([8], tl.int64, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(ids_lds, (sel8,)), sel_ids)
    # 2. Quantize x[K] into LDS once and hoist scale vectors
    words_lds = tle.gpu.alloc([K // 4], tl.int32, nv_mma_shared_layout=False)
    d_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    s_lds = tle.gpu.alloc([K // 32], tl.float32, nv_mma_shared_layout=False)
    _q8_quant_q4_lds(value, words_lds, d_lds, s_lds, K, 0)
    tl.debug_barrier()
    pair = tl.arange(0, 32)[None, :]
    d_xe = tl.load(tle.gpu.local_ptr(d_lds, (pair * 2,)))
    s_xe = tl.load(tle.gpu.local_ptr(s_lds, (pair * 2,)))
    d_xo = tl.load(tle.gpu.local_ptr(d_lds, (pair * 2 + 1,)))
    s_xo = tl.load(tle.gpu.local_ptr(s_lds, (pair * 2 + 1,)))
    # 3. 20-WGP LB routed gate_up
    p = shard_index.to(tl.int32)
    sb = (p // 20) * 4 + tl.minimum(p % 20, 4)
    fb = p - sb
    use_lb = (grid_size == 64) & (TOTAL_TASKS == 1024)
    t_start = tl.where(use_lb, sb * 12 + fb * 17 + tl.minimum(fb, 16), p)
    t_count = tl.where(use_lb, tl.where((p % 20) < 4, 12, 17 + (fb < 16).to(tl.int32)), (TOTAL_TASKS - p + grid_size - 1) // grid_size)
    t_step = tl.where(use_lb, 1, grid_size)
    route0 = t_start // TILES_PER_ROUTE
    e0_off = tl.load(tle.gpu.local_ptr(ids_lds, (route0,))) * N * ROW_BYTES
    e1_off = tl.load(tle.gpu.local_ptr(ids_lds, (tl.minimum(route0 + 1, ROUTES - 1),))) * N * ROW_BYTES
    for ti in tl.range(0, t_count, num_stages=1, loop_unroll_factor=1):
        task = t_start + ti * t_step
        route = task // TILES_PER_ROUTE
        row_base = (task % TILES_PER_ROUTE) * 4
        expert_off = tl.where(use_lb, tl.where(route == route0, e0_off, e1_off), tl.load(tle.gpu.local_ptr(ids_lds, (route,))) * N * ROW_BYTES)
        r = row_base + tl.arange(0, 4)
        rows4 = expert_off + r.to(tl.int64) * ROW_BYTES
        vg, vu = _q4_k_q8_gate_up_rows4_k2048_hoisted(words_lds, d_xe, s_xe, d_xo, s_xo, gate_bank, up_bank, rows4)
        tl.store(result + route * N + r, (vg / (1.0 + libdevice.exp(-vg))) * vu)
    # 4. Shared expert gate_up_silu (8 rows/CTA, reuses words_lds & hoisted scales)
    for s_sub in tl.static_range(0, 8, 4):
        sr = shard_index * 8 + s_sub + tl.arange(0, 4)
        srows4 = sr.to(tl.int64) * ROW_BYTES
        svg, svu = _q4_k_q8_gate_up_rows4_k2048_hoisted(words_lds, d_xe, s_xe, d_xo, s_xo, shared_gate_w, shared_up_w, srows4)
        tl.store(shared_out + sr, (svg / (1.0 + libdevice.exp(-svg))) * svu)


@triton.jit
def routed_down_amd_coop(value, ids, down_bank, scores, result,
                         K: tl.constexpr, N: tl.constexpr,
                         ROUTES: tl.constexpr, IS_Q6: tl.constexpr,
                         shard_index, grid_size):
    BLOCK_BYTES: tl.constexpr = 210 if IS_Q6 else 144
    ROW_BYTES: tl.constexpr = (K // 256) * BLOCK_BYTES
    GROUPS_PER_ROUTE: tl.constexpr = K // 32
    TOTAL_TASKS: tl.constexpr = N // 8
    words_lds = tle.gpu.alloc([ROUTES * (K // 4)], tl.int32, nv_mma_shared_layout=False)
    d_lds = tle.gpu.alloc([ROUTES * GROUPS_PER_ROUTE], tl.float32, nv_mma_shared_layout=False)
    if IS_Q6:
        aux_lds = tle.gpu.alloc([ROUTES * (K // 16)], tl.int32, nv_mma_shared_layout=False)
        _q8_quant_q6_lds(value, words_lds, d_lds, aux_lds, ROUTES * K, 0)
    else:
        aux_lds = tle.gpu.alloc([ROUTES * GROUPS_PER_ROUTE], tl.float32, nv_mma_shared_layout=False)
        _q8_quant_q4_lds(value, words_lds, d_lds, aux_lds, ROUTES * K, 0)
    tl.debug_barrier()
    ids_lds = tle.gpu.alloc([ROUTES], tl.int64, nv_mma_shared_layout=False)
    sc_lds = tle.gpu.alloc([ROUTES], tl.float32, nv_mma_shared_layout=False)
    rt_init = tl.arange(0, ROUTES)
    tl.store(tle.gpu.local_ptr(ids_lds, (rt_init,)), tl.load(ids + rt_init).to(tl.int64))
    tl.store(tle.gpu.local_ptr(sc_lds, (rt_init,)), tl.load(scores + rt_init).to(tl.float32))
    tl.debug_barrier()
    idx16 = tl.arange(0, 16)
    is_hi = idx16 >= 8
    p = shard_index.to(tl.int32)
    sb = (p // 20) * 4 + tl.minimum(p % 20, 4)
    fb = p - sb
    use_lb = (grid_size == 64) & (TOTAL_TASKS == 256)
    t_start = tl.where(use_lb, sb * 3 + fb * 4 + tl.minimum(fb, 16), p)
    t_count = tl.where(use_lb, tl.where((p % 20) < 4, 3, 4 + (fb < 16).to(tl.int32)), (TOTAL_TASKS - p + grid_size - 1) // grid_size)
    t_step = tl.where(use_lb, 1, grid_size)
    for ti in tl.range(0, t_count, loop_unroll_factor=1):
        task = t_start + ti * t_step
        row_base = task * 8
        r = row_base + tl.arange(0, 8)
        if K == 512 and ROUTES % 2 == 0:
            r16 = row_base + (idx16 % 8)
            total = tl.zeros((8,), tl.float32)
            for rt0 in tl.range(0, ROUTES, 2, num_stages=1, loop_unroll_factor=1):
                e0 = tl.load(tle.gpu.local_ptr(ids_lds, (rt0,)))
                e1 = tl.load(tle.gpu.local_ptr(ids_lds, (rt0 + 1,)))
                s0 = tl.load(tle.gpu.local_ptr(sc_lds, (rt0,)))
                s1 = tl.load(tle.gpu.local_ptr(sc_lds, (rt0 + 1,)))
                e16 = tl.where(is_hi, e1, e0)
                rows16 = (e16 * N + r16.to(tl.int64)) * ROW_BYTES
                g_offs16 = tl.where(is_hi, (rt0 + 1) * GROUPS_PER_ROUTE, rt0 * GROUPS_PER_ROUTE)
                if IS_Q6:
                    v16 = _q6_k_q8_rows16_2rt(words_lds, d_lds, aux_lds, down_bank, rows16, g_offs16, K)
                else:
                    v16 = _q4_k_q8_rows16_2rt(words_lds, d_lds, aux_lds, down_bank, rows16, g_offs16, K)
                v0, v1 = tl.split(tl.permute(tl.reshape(v16, (2, 8)), (1, 0)))
                total += v0 * s0 + v1 * s1
            tl.store(result + r, total)
        else:
            total = tl.zeros((8,), tl.float32)
            for rt in tl.static_range(ROUTES):
                expert = tl.load(ids + rt).to(tl.int64)
                score = tl.load(scores + rt).to(tl.float32)
                rows8 = (expert * N + r.to(tl.int64)) * ROW_BYTES
                if IS_Q6:
                    v = _q6_k_q8_rows8(words_lds, d_lds, aux_lds, down_bank, rows8, K, rt * GROUPS_PER_ROUTE)
                else:
                    v = _q4_k_q8_rows8(words_lds, d_lds, aux_lds, down_bank, rows8, K, rt * GROUPS_PER_ROUTE)
                total += v * score
            tl.store(result + r, total)
