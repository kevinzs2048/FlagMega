# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-side lazy GGUF Per-Layer Embedding (PLE) n-gram lookup for Qwen4."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import mmap
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np

from flagmega.errors import ImporterError


if sys.platform == "win32":
    class _WIN32_MEMORY_RANGE_ENTRY(ctypes.Structure):
        _fields_ = [("VirtualAddress", ctypes.c_void_p), ("NumberOfBytes", ctypes.c_size_t)]

    try:
        _K32 = ctypes.windll.kernel32
        _K32.GetCurrentProcess.restype = ctypes.c_void_p
        _K32.PrefetchVirtualMemory.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_WIN32_MEMORY_RANGE_ENTRY),
            ctypes.c_ulong,
        ]
        _K32.PrefetchVirtualMemory.restype = ctypes.c_int
        _WIN32_HPROC = _K32.GetCurrentProcess()
        _WIN32_PREFETCH = _K32.PrefetchVirtualMemory
    except Exception:
        _WIN32_HPROC = None
        _WIN32_PREFETCH = None
else:
    _WIN32_HPROC = None
    _WIN32_PREFETCH = None


def _win32_prefetch_rows(base_addr: int, idx: np.ndarray, row_nbytes: int) -> None:
    """Batch-issue concurrent NVMe page faults for mmap rows via Win32 PrefetchVirtualMemory."""
    if _WIN32_PREFETCH is None or idx.size < 2:
        return
    # Issue in batches up to 512 entries to keep stack/array allocations tiny.
    n = int(idx.size)
    row_nb = int(row_nbytes)
    for start in range(0, n, 512):
        chunk = idx[start : start + 512]
        m = int(chunk.size)
        arr = (_WIN32_MEMORY_RANGE_ENTRY * m)()
        for j, r in enumerate(chunk.tolist()):
            arr[j].VirtualAddress = base_addr + r * row_nb
            arr[j].NumberOfBytes = row_nb
        _WIN32_PREFETCH(_WIN32_HPROC, m, arr, 0)


def ngram_rows(
    token: int,
    context: Sequence[int],
    *,
    eos: int,
    multipliers: Sequence[int],
    sizes: Sequence[int],
    offsets: Sequence[int],
    heads_per_ngram: int,
) -> list[int]:
    """Compute global PLE table row indices matching llama.cpp qwen4exp.cpp."""
    mask64 = (1 << 64) - 1
    n_gram = len(multipliers)
    ctx = [int(token)]
    cut = False
    n_prev = n_gram - 1
    for s in range(1, n_gram):
        prev_idx = len(context) - s
        prev_tok = int(context[prev_idx]) if prev_idx >= 0 else -1
        if cut or prev_tok < 0 or prev_tok == eos:
            cut = True
            ctx.append(int(eos))
        else:
            ctx.append(prev_tok)
    rows: list[int] = []
    mixed = (ctx[0] * int(multipliers[0])) & mask64
    for n in range(2, n_gram + 1):
        mixed = (mixed ^ ((ctx[n - 1] * int(multipliers[n - 1])) & mask64)) & mask64
        base = (n - 2) * heads_per_ngram
        for g in range(heads_per_ngram):
            h_i = base + g
            rows.append(int(mixed % int(sizes[h_i]) + int(offsets[h_i])))
    return rows


def dequantize_q5_0_bytes(raw: bytes, num_rows: int, row_dim: int) -> np.ndarray:
    """Vectorized bit-exact Q5_0 dequantization matching ggml dequantize_row_q5_0."""
    if row_dim % 32 != 0:
        raise ValueError(f"Q5_0 row_dim must be a multiple of 32, got {row_dim}.")
    nb = row_dim // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(num_rows * nb, 22)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # (N, 1)
    qh = blocks[:, 2:6].copy().view(np.uint32)  # (N, 1)
    qs = blocks[:, 6:22]  # (N, 16)
    shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
    shifts_hi = shifts_lo + 16
    xh0 = (((qh >> shifts_lo) & np.uint32(1)) << np.uint32(4)).astype(np.int32)
    xh1 = (((qh >> shifts_hi) & np.uint32(1)) << np.uint32(4)).astype(np.int32)
    x0 = ((qs & np.uint8(0x0F)).astype(np.int32) | xh0) - 16
    x1 = ((qs >> np.uint8(4)).astype(np.int32) | xh1) - 16
    out = np.empty((num_rows * nb, 32), dtype=np.float32)
    out[:, :16] = x0.astype(np.float32) * d
    out[:, 16:] = x1.astype(np.float32) * d
    return out.reshape(num_rows, row_dim)


def dequantize_q8_0_bytes(raw: bytes, num_rows: int, row_dim: int) -> np.ndarray:
    """Vectorized bit-exact Q8_0 dequantization."""
    if row_dim % 32 != 0:
        raise ValueError(f"Q8_0 row_dim must be a multiple of 32, got {row_dim}.")
    nb = row_dim // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(num_rows * nb, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(num_rows, row_dim)


def dequantize_q4_k_bytes(raw: bytes, num_rows: int, row_dim: int) -> np.ndarray:
    """Vectorized bit-exact Q4_K dequantization matching ggml dequantize_row_q4_K."""
    if row_dim % 256 != 0:
        raise ValueError(f"Q4_K row_dim must be a multiple of 256, got {row_dim}.")
    nb = row_dim // 256
    n = num_rows * nb
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n, 144)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)       # (n, 1)
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)    # (n, 1)
    sc = blocks[:, 4:16]                                                # (n, 12)
    qs = blocks[:, 16:144]                                              # (n, 128)
    scales = np.empty((n, 8), dtype=np.uint8)
    mins = np.empty((n, 8), dtype=np.uint8)
    scales[:, 0:4] = sc[:, 0:4] & np.uint8(63)
    mins[:, 0:4] = sc[:, 4:8] & np.uint8(63)
    scales[:, 4:8] = (sc[:, 8:12] & np.uint8(0x0F)) | ((sc[:, 0:4] >> np.uint8(6)) << np.uint8(4))
    mins[:, 4:8] = (sc[:, 8:12] >> np.uint8(4)) | ((sc[:, 4:8] >> np.uint8(6)) << np.uint8(4))
    d1 = d * scales.astype(np.float32)        # (n, 8)
    m1 = dmin * mins.astype(np.float32)       # (n, 8)
    out = np.empty((n, 8, 32), dtype=np.float32)
    for j in range(4):
        q = qs[:, j * 32:(j + 1) * 32]
        out[:, 2 * j, :] = d1[:, 2 * j:2 * j + 1] * (q & np.uint8(0x0F)).astype(np.float32) - m1[:, 2 * j:2 * j + 1]
        out[:, 2 * j + 1, :] = d1[:, 2 * j + 1:2 * j + 2] * (q >> np.uint8(4)).astype(np.float32) - m1[:, 2 * j + 1:2 * j + 2]
    return out.reshape(num_rows, row_dim)


def _row_bytes(quant_type: str, row_dim: int) -> int:
    if quant_type == "Q5_0":
        return (row_dim // 32) * 22
    if quant_type == "Q8_0":
        return (row_dim // 32) * 34
    if quant_type == "Q4_K":
        return (row_dim // 256) * 144
    if quant_type in ("F16", "BF16"):
        return row_dim * 2
    if quant_type == "F32":
        return row_dim * 4
    raise ImporterError(f"Unsupported PLE table storage type {quant_type!r}.")


_DEQUANT_DLL = None
_DEQUANT_DLL_TRIED = False


def _load_dequant_dll():
    global _DEQUANT_DLL, _DEQUANT_DLL_TRIED
    if _DEQUANT_DLL_TRIED:
        return _DEQUANT_DLL
    _DEQUANT_DLL_TRIED = True
    if os.environ.get("FLAGMEGA_NATIVE_DEQUANT", "1") == "0":
        return None
    candidates: list[Path] = []
    env_head = os.environ.get("FLAGMEGA_HEXAGON_HOST_HEAD_LIBRARY")
    if env_head:
        candidates.append(Path(env_head))
    env_host = os.environ.get("FLAGMEGA_HEXAGON_HOST_LIBRARY")
    if env_host:
        candidates.append(Path(env_host).parent / "flagmega_host_head.dll")
    for cand in candidates:
        if cand.is_file():
            try:
                dll = ctypes.CDLL(str(cand), winmode=0) if os.name == "nt" else ctypes.CDLL(str(cand))
                for fn_name in ("flagmega_dequant_q5_0_raw", "flagmega_dequant_q8_0_raw", "flagmega_dequant_q4_k_raw"):
                    fn = getattr(dll, fn_name, None)
                    if fn is not None:
                        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
                        fn.restype = None
                _DEQUANT_DLL = dll
                return dll
            except Exception:
                pass
    return None


def _system_ram_gb() -> float:
    if sys.platform == "win32":
        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        try:
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullTotalPhys) / float(1 << 30)
        except Exception:
            pass
    return 0.0


def _dequantize_rows(raw: bytes | np.ndarray, num_rows: int, row_dim: int, quant_type: str) -> np.ndarray:
    dll = _load_dequant_dll()
    if dll is not None and quant_type in ("Q5_0", "Q8_0", "Q4_K"):
        fn_name = {
            "Q5_0": "flagmega_dequant_q5_0_raw",
            "Q8_0": "flagmega_dequant_q8_0_raw",
            "Q4_K": "flagmega_dequant_q4_k_raw",
        }[quant_type]
        fn = getattr(dll, fn_name, None)
        if fn is not None:
            buf = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, dtype=np.uint8)
            if not buf.flags.c_contiguous:
                buf = np.ascontiguousarray(buf)
            out = np.empty((num_rows, row_dim), dtype=np.float32)
            fn(int(buf.ctypes.data), int(num_rows), int(row_dim), int(out.ctypes.data))
            return out
    if isinstance(raw, np.ndarray):
        raw = raw.tobytes()
    if quant_type == "Q5_0":
        return dequantize_q5_0_bytes(raw, num_rows, row_dim)
    if quant_type == "Q8_0":
        return dequantize_q8_0_bytes(raw, num_rows, row_dim)
    if quant_type == "Q4_K":
        return dequantize_q4_k_bytes(raw, num_rows, row_dim)
    if quant_type == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(num_rows, row_dim)
    if quant_type == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(num_rows, row_dim)
    if quant_type == "F32":
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(num_rows, row_dim)
    raise ImporterError(f"Unsupported PLE table storage type {quant_type!r}.")


class PleGgufHostTable:
    """Lazy byte-range reader for Qwen4's ~14 GB `per_layer_token_embd.weight`."""

    def __init__(self, metadata: Mapping[str, object], *, path: str | Path | None = None) -> None:
        source_path = Path(path) if path is not None else Path(str(metadata["gguf_path"]))
        if not source_path.is_file():
            raise ImporterError(f"PLE GGUF table file not found: {source_path}")
        self.path = source_path.resolve()
        self.quant_type = str(metadata["quant_type"])
        self.data_offset = int(metadata["data_offset"])
        self.num_rows = int(metadata["num_rows"])
        self.row_dim = int(metadata["row_dim"])
        self.ngram_size = int(metadata["ngram_size"])
        self.heads_per_ngram = int(metadata["heads_per_ngram"])
        self.n_heads = int(metadata["n_heads"])
        self.embed_dim = int(metadata["embed_dim"])
        self.eos_token_id = int(metadata["eos_token_id"])
        self.multipliers = tuple(int(x) for x in metadata["layer_multipliers"])
        self.offsets = tuple(int(x) for x in metadata["head_offsets"])
        self.sizes = tuple(int(x) for x in metadata["head_vocab_sizes"])
        self.row_nbytes = _row_bytes(self.quant_type, self.row_dim)
        if self.n_heads * self.row_dim != self.embed_dim:
            raise ImporterError("PLE embed_dim does not match n_heads * row_dim.")
        self._fh = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self._table: np.ndarray | None = None
        self._io_pool: ThreadPoolExecutor | None = None
        self._cache_keys: np.ndarray | None = None
        self._cache_vals: np.ndarray | None = None
        self._cache_mask: np.uint64 = np.uint64(0)
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            total_bytes = self.num_rows * self.row_nbytes
            if self.data_offset + total_bytes <= len(self._mm):
                self._table = np.frombuffer(
                    self._mm,
                    dtype=np.uint8,
                    count=total_bytes,
                    offset=self.data_offset,
                ).reshape(self.num_rows, self.row_nbytes)
        except (OSError, ValueError):
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            self._table = None
        # Compact packed hot-row cache (default 48 MiB on <=32 GiB RAM; 512 MiB on >=40 GiB RAM -> 5.6M Q5_0 rows!).
        # Only allocated for large multi-GB tables (> 16 MiB) so tiny unit-test tables stay near-zero RAM.
        default_cache_mb = "512" if _system_ram_gb() >= 40.0 else "48"
        cache_mb = int(os.environ.get("FLAGMEGA_PLE_CACHE_MB", default_cache_mb))
        if cache_mb > 0 and self.num_rows * self.row_nbytes > (16 << 20):
            slot_bytes = 8 + self.row_nbytes
            max_slots = (cache_mb << 20) // slot_bytes
            n_slots = 1
            while (n_slots << 1) <= max_slots and (n_slots << 1) <= self.num_rows:
                n_slots <<= 1
            if n_slots >= 1024:
                self._cache_keys = np.full(n_slots, -1, dtype=np.int64)
                self._cache_vals = np.empty((n_slots, self.row_nbytes), dtype=np.uint8)
                self._cache_mask = np.uint64(n_slots - 1)

    def _gather_mmap_rows(self, idx: np.ndarray) -> np.ndarray:
        tbl = self._table
        assert tbl is not None
        # Batch-issue concurrent NVMe page faults on Windows via PrefetchVirtualMemory
        # (cuts 16-row cold decode PLE from ~2.7 ms QD=1 to ~0.4 ms QD=16, zero extra RAM, bit-exact).
        if _WIN32_PREFETCH is not None and idx.size >= 2 and self.num_rows * self.row_nbytes > (16 << 20):
            _win32_prefetch_rows(int(tbl.ctypes.data), idx, self.row_nbytes)
        # For multi-token prefill chunks on 32 GB machines where the 13.1 GiB PLE table spills
        # to NVMe SSD, parallelizing mmap gathers across 16 worker threads drives NVMe at QD=16
        # instead of QD=1 (5-10x faster cold SSD page-fault throughput, zero extra RAM, bit-exact).
        if idx.size >= 512:
            if self._io_pool is None:
                self._io_pool = ThreadPoolExecutor(max_workers=16)
            out = np.empty((idx.size, self.row_nbytes), dtype=np.uint8)
            n_chunks = 16
            step = (idx.size + n_chunks - 1) // n_chunks
            def _gather_slice(start: int, stop: int) -> None:
                out[start:stop] = tbl[idx[start:stop]]
            futs = [
                self._io_pool.submit(_gather_slice, s, min(s + step, idx.size))
                for s in range(0, idx.size, step)
            ]
            for f in futs:
                f.result()
            return out
        return np.ascontiguousarray(tbl[idx])

    def _read_rows_raw(self, row_ids: Sequence[int]) -> bytes:
        if self._table is not None:
            idx = np.asarray(row_ids, dtype=np.int64)
            if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= self.num_rows):
                bad = int(idx[(idx < 0) | (idx >= self.num_rows)][0])
                raise ImporterError(f"PLE row index {bad} out of range [0, {self.num_rows}).")
            if self._cache_keys is not None and idx.size > 0:
                slots = (idx.astype(np.uint64) * np.uint64(2654435761)) & self._cache_mask
                hit = self._cache_keys[slots] == idx
                n_hit = int(hit.sum())
                self.cache_hits += n_hit
                self.cache_misses += int(idx.size - n_hit)
                if n_hit == idx.size:
                    return np.ascontiguousarray(self._cache_vals[slots])
                out = np.empty((idx.size, self.row_nbytes), dtype=np.uint8)
                if n_hit > 0:
                    out[hit] = self._cache_vals[slots[hit]]
                miss_pos = np.flatnonzero(~hit)
                miss_idx = idx[miss_pos]
                missed = self._gather_mmap_rows(miss_idx)
                out[miss_pos] = missed
                miss_slots = slots[miss_pos]
                self._cache_keys[miss_slots] = miss_idx
                self._cache_vals[miss_slots] = missed
                return out
            return self._gather_mmap_rows(idx)
        buf = bytearray(len(row_ids) * self.row_nbytes)
        mv = memoryview(buf)
        fh = self._fh
        base = self.data_offset
        stride = self.row_nbytes
        for i, row in enumerate(row_ids):
            if not 0 <= row < self.num_rows:
                raise ImporterError(f"PLE row index {row} out of range [0, {self.num_rows}).")
            fh.seek(base + row * stride)
            chunk = fh.read(stride)
            if len(chunk) != stride:
                raise ImporterError(f"Short read from PLE table {self.path} at row {row}.")
            mv[i * stride:(i + 1) * stride] = chunk
        return bytes(buf)

    def gather_tokens(
        self,
        tokens: Sequence[int],
        history: Sequence[int],
        *,
        pad_to: int | None = None,
    ):
        """Gather `[T_out, embed_dim]` FP32 PLE rows for a decode token or prefill chunk."""
        import torch

        n_tokens = len(tokens)
        if n_tokens <= 0:
            raise ValueError("PLE gather requires at least one token.")
        total = n_tokens if pad_to is None else int(pad_to)
        if total < n_tokens:
            raise ValueError(f"PLE pad_to={total} is smaller than {n_tokens} tokens.")
        row_ids: list[int] = []
        prefix = list(history[-(self.ngram_size - 1):]) if self.ngram_size > 1 else []
        for tok in tokens:
            row_ids.extend(
                ngram_rows(
                    int(tok),
                    prefix,
                    eos=self.eos_token_id,
                    multipliers=self.multipliers,
                    sizes=self.sizes,
                    offsets=self.offsets,
                    heads_per_ngram=self.heads_per_ngram,
                )
            )
            if self.ngram_size > 1:
                prefix.append(int(tok))
                if len(prefix) > self.ngram_size - 1:
                    prefix.pop(0)
        raw = self._read_rows_raw(row_ids)
        arr = _dequantize_rows(raw, n_tokens * self.n_heads, self.row_dim, self.quant_type)
        arr = arr.reshape(n_tokens, self.embed_dim)
        if total > n_tokens:
            padded = np.empty((total, self.embed_dim), dtype=np.float32)
            padded[:n_tokens] = arr
            padded[n_tokens:] = arr[n_tokens - 1]
            arr = padded
        return torch.from_numpy(np.ascontiguousarray(arr))

    def gather_decode(self, token: int, history: Sequence[int]):
        return self.gather_tokens((int(token),), history, pad_to=1)

    def close(self) -> None:
        if getattr(self, "_io_pool", None) is not None:
            self._io_pool.shutdown(wait=False)
            self._io_pool = None
        self._cache_keys = None
        self._cache_vals = None
        self._table = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "PleGgufHostTable":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class TokenEmbedGgufHostTable:
    """Lazy byte-range reader for GGUF `token_embd.weight` (~0.5 GiB saved from MCDM dmabuf)."""

    def __init__(self, metadata: Mapping[str, object], *, path: str | Path | None = None) -> None:
        source_path = Path(path) if path is not None else Path(str(metadata["gguf_path"]))
        if not source_path.is_file():
            raise ImporterError(f"Token embedding GGUF file not found: {source_path}")
        self.path = source_path.resolve()
        self.quant_type = str(metadata["quant_type"])
        self.data_offset = int(metadata["data_offset"])
        self.vocab_size = int(metadata["vocab_size"])
        self.hidden_size = int(metadata["hidden_size"])
        self.row_nbytes = _row_bytes(self.quant_type, self.hidden_size)
        self._fh = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self._table: np.ndarray | None = None
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            total_bytes = self.vocab_size * self.row_nbytes
            if self.data_offset + total_bytes <= len(self._mm):
                self._table = np.frombuffer(
                    self._mm,
                    dtype=np.uint8,
                    count=total_bytes,
                    offset=self.data_offset,
                ).reshape(self.vocab_size, self.row_nbytes)
        except (OSError, ValueError):
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            self._table = None

    def gather_tokens(self, tokens: Sequence[int], *, pad_to: int | None = None):
        """Gather `[T_out, hidden_size]` FP32 embeddings for a decode token or prefill chunk."""
        import torch

        n_tokens = len(tokens)
        if n_tokens <= 0:
            raise ValueError("Token embedding gather requires at least one token.")
        total = n_tokens if pad_to is None else int(pad_to)
        if total < n_tokens:
            raise ValueError(f"Token embedding pad_to={total} is smaller than {n_tokens} tokens.")
        if self._table is not None:
            if n_tokens == 1:
                tok = int(tokens[0])
                if not 0 <= tok < self.vocab_size:
                    raise ImporterError(f"Token ID {tok} out of range [0, {self.vocab_size}).")
                raw = self._table[tok : tok + 1]
            else:
                idx = np.asarray(tokens, dtype=np.int64)
                if int(idx.min()) < 0 or int(idx.max()) >= self.vocab_size:
                    bad = int(idx[(idx < 0) | (idx >= self.vocab_size)][0])
                    raise ImporterError(f"Token ID {bad} out of range [0, {self.vocab_size}).")
                raw = np.ascontiguousarray(self._table[idx])
        else:
            buf = bytearray(n_tokens * self.row_nbytes)
            mv = memoryview(buf)
            fh = self._fh
            base = self.data_offset
            stride = self.row_nbytes
            for i, tok in enumerate(tokens):
                row = int(tok)
                if not 0 <= row < self.vocab_size:
                    raise ImporterError(f"Token ID {row} out of range [0, {self.vocab_size}).")
                fh.seek(base + row * stride)
                chunk = fh.read(stride)
                if len(chunk) != stride:
                    raise ImporterError(f"Short read from token embedding {self.path} at row {row}.")
                mv[i * stride:(i + 1) * stride] = chunk
            raw = bytes(buf)
        arr = _dequantize_rows(raw, n_tokens, self.hidden_size, self.quant_type)
        if total > n_tokens:
            padded = np.empty((total, self.hidden_size), dtype=np.float32)
            padded[:n_tokens] = arr
            padded[n_tokens:] = arr[n_tokens - 1]
            arr = padded
        return torch.from_numpy(np.ascontiguousarray(arr))

    def gather_decode(self, token: int):
        return self.gather_tokens((int(token),), pad_to=1)

    def close(self) -> None:
        self._table = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "TokenEmbedGgufHostTable":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


__all__ = [
    "PleGgufHostTable",
    "TokenEmbedGgufHostTable",
    "dequantize_q5_0_bytes",
    "dequantize_q8_0_bytes",
    "ngram_rows",
]
