# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read checkpoint-native n-gram rows into the Qwen4 decode input."""

from bisect import bisect_right
from itertools import accumulate
import os

from flagmega.errors import ImporterError
from flagmega.importer.qwen4_moe.modelopt import quantized_layers, scalar_range
from flagmega.ir import DType
from flagmega.runtime.host_fp8 import dequantize_row
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements


def packed_ple_row_bytes(info, row_width):
    encoding = info.quant_type
    if encoding not in {"IQ4_NL", "Q4_0", "Q5_0", "Q8_0"}:
        raise ImporterError(f"Unsupported Qwen4 PLE table storage {encoding!r} for {info.key!r}.")
    block = block_elements(encoding)
    row_bytes = row_width // block * BLOCK_BYTES[encoding]
    if (info.shape[1:] != (row_width,) or info.shape[0] <= 0 or row_width % block
            or info.physical_shape != (info.shape[0], row_bytes)):
        raise ImporterError(f"Malformed Qwen4 {encoding} PLE table {info.key!r}.")
    return row_bytes


def ngram_rows(token, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Return global row numbers using signed int64 hash arithmetic and EOS padding."""
    def int64(value):
        return (value + (1 << 63)) % (1 << 64) - (1 << 63)

    mixed = int64(token * multipliers[0])
    rows = []
    boundary = False
    for position, previous in enumerate(reversed(context), start=1):
        boundary = boundary or previous == eos
        mixed ^= int64((eos if boundary else previous) * multipliers[position])
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.extend(mixed % sizes[i] + offsets[i] for i in range(begin, end))
    return rows


class PleHostTable:
    """Gather rows with byte-range reads from the original checkpoint."""

    def __init__(self, checkpoint, config, model_prefix, layer, *, pin_memory=False):
        import torch

        self.config = config
        self._files = {}
        self.scale_ranges = None
        gguf = checkpoint.config.get("gguf")
        if gguf:
            self.multipliers, self.sizes, self.offsets = (
                tuple(gguf[f"ple_{name}"]) for name in ("multipliers", "sizes", "offsets"))
            key = f"{model_prefix}layers.{layer}.ple.ple_embedding.weight"
            info = checkpoint.tensor_info(key)
            self.row_width = config.ple_embed_dim // config.ngram_heads
            self.row_bytes = packed_ple_row_bytes(info, self.row_width)
            source = checkpoint.tensor_byte_range(key)
            if source is None or source.nbytes != info.shape[0] * self.row_bytes:
                raise ImporterError(f"Malformed Qwen4 PLE byte range for {key!r}.")
            self.ranges = [source]
            self.shard_ends = (info.shape[0],)
            self._verify_rows()
            self.host = torch.empty((config.ngram_heads, self.row_bytes), dtype=torch.uint8, pin_memory=pin_memory)
            self._host_bytes = memoryview(self.host.numpy()).cast("B")
            return
        prefix = f"{model_prefix}layers.{layer}.ple.ple_embedding."
        names = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
        self.multipliers, self.sizes, self.offsets = (
            tuple(checkpoint.load_tensor(prefix + name, device="cpu").tolist()) for name in names
        )
        self.row_width = config.ple_embed_dim // config.ngram_heads
        embedding = prefix + "ngram_embedding"
        fp8 = quantized_layers(checkpoint).get(embedding) == {"quant_algo": "FP8"}
        dtype = DType.FLOAT8_E4M3FN if fp8 else DType.BFLOAT16
        self.row_bytes = self.row_width * dtype.itemsize
        shared_scale = None
        if fp8:
            keys = frozenset(checkpoint.keys)
            scale_key = embedding + ".weight_scale"
            if scale_key in keys:
                shared_scale = scalar_range(checkpoint, scale_key)
            self.scale_ranges = []
        self.ranges = []
        counts = []
        for index in range(config.split_ngram_parts):
            key = f"{embedding}.shard_{index}.weight"
            info = checkpoint.tensor_info(key)
            source = checkpoint.tensor_byte_range(key)
            if (source is None or info.dtype != dtype or len(info.shape) != 2
                    or info.shape[0] <= 0 or info.shape[1] != self.row_width
                    or source.nbytes != info.shape[0] * self.row_bytes):
                raise ImporterError(f"Malformed Qwen4 PLE table shard {key!r}.")
            self.ranges.append(source)
            if fp8:
                scale_key = key + "_scale"
                if shared_scale is not None and scale_key in keys:
                    raise ImporterError(f"Qwen4 PLE table {embedding!r} has both table and shard scales.")
                self.scale_ranges.append(shared_scale or scalar_range(checkpoint, scale_key, rows=info.shape[0]))
            counts.append(info.shape[0])
        self.shard_ends = tuple(accumulate(counts))
        self._verify_rows()
        self.host = torch.empty((1, config.ple_embed_dim), dtype=torch.bfloat16, pin_memory=pin_memory)
        self._host_bytes = memoryview(self.host.view(torch.uint8).numpy()).cast("B")

    def _verify_rows(self):
        if (len(self.multipliers) != self.config.ngram_size
                or len(self.sizes) != self.config.ngram_heads or len(self.offsets) != self.config.ngram_heads
                or any(size <= 0 or offset < 0 for size, offset in zip(self.sizes, self.offsets))):
            raise ImporterError("Qwen4 PLE n-gram metadata does not match the configured heads.")
        if max(size + offset for size, offset in zip(self.sizes, self.offsets)) > self.shard_ends[-1]:
            raise ImporterError("Qwen4 PLE n-gram offsets exceed the sharded embedding.")

    def _read(self, source, offset, nbytes):
        if source.path not in self._files:
            self._files[source.path] = os.open(source.path, os.O_RDONLY)
        payload = os.pread(self._files[source.path], nbytes, source.offset + offset)
        if len(payload) != nbytes:
            raise ImporterError(f"Short PLE row read from {source.path}.")
        return payload

    def gather(self, token, context):
        if (len(context) != self.config.ngram_size - 1
                or any(type(value) is not int or not 0 <= value < self.config.vocab_size
                       for value in (*context, token))):
            raise ValueError("Qwen4 PLE requires a current token and a complete, valid token history.")
        rows = ngram_rows(token, context, eos=self.config.eos_token_id, multipliers=self.multipliers,
                          sizes=self.sizes, offsets=self.offsets, heads_per_ngram=self.config.heads_per_ngram)
        for head, row in enumerate(rows):
            shard = bisect_right(self.shard_ends, row)
            local = row - (self.shard_ends[shard - 1] if shard else 0)
            payload = self._read(self.ranges[shard], local * self.row_bytes, self.row_bytes)
            if self.scale_ranges is not None:
                scale, per_row = self.scale_ranges[shard]
                payload = dequantize_row(payload, self._read(scale, local * 4 if per_row else 0, 4), "bfloat16")
            start = head * len(payload)
            self._host_bytes[start:start + len(payload)] = payload
        return self.host

    def close(self):
        for fd in self._files.values():
            os.close(fd)
        self._files.clear()
