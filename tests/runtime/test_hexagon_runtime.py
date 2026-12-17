# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The Hexagon runtime pieces that need no DSP: buffer views over host memory."""

import ctypes

import torch

from flagmega.runtime.device.hexagon import HexagonBuffer


def test_buffer_views_alias_the_buffer_memory():
    storage = (ctypes.c_ubyte * 64)()
    buffer = HexagonBuffer(fd=-1, address=ctypes.addressof(storage), nbytes=64)
    floats = buffer.tensor(torch.float32, (2, 4))
    floats.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4))
    assert floats.data_ptr() == buffer.address
    assert torch.equal(buffer.tensor(torch.float32)[:8], torch.arange(8, dtype=torch.float32))
    assert bytes(storage)[4:8] == torch.tensor([1.0]).numpy().tobytes()
