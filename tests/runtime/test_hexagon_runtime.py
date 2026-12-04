# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon device family pieces that need no DSP: registry mapping, buffer
views over host memory, and the no-session contract."""

import ctypes

import pytest
import torch

from flagmega.errors import RuntimeContractError
from flagmega.runtime.device import device_runtime, device_type_of
from flagmega.runtime.device.hexagon import HexagonBuffer, HexagonRuntime, HexagonSession


def test_hexagon_device_strings_select_the_hexagon_family():
    assert device_type_of("hexagon:0") == "hexagon"
    runtime = device_runtime("hexagon:1")
    assert isinstance(runtime, HexagonRuntime) and runtime is device_runtime("hexagon")
    assert not runtime.supports_graph_capture


def test_buffer_views_alias_the_buffer_memory():
    storage = (ctypes.c_ubyte * 64)()
    buffer = HexagonBuffer(fd=-1, address=ctypes.addressof(storage), nbytes=64)
    floats = buffer.tensor(torch.float32, (2, 4))
    floats.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4))
    assert floats.data_ptr() == buffer.address
    assert torch.equal(buffer.tensor(torch.float32)[:8], torch.arange(8, dtype=torch.float32))
    assert bytes(storage)[4:8] == torch.tensor([1.0]).numpy().tobytes()


def test_runtime_without_a_session_is_unavailable():
    if HexagonSession._open:
        pytest.skip("A real Hexagon session is open in this process.")
    runtime = HexagonRuntime()
    assert not runtime.is_available() and runtime.memory_allocated() == 0
    with pytest.raises(RuntimeContractError, match="No Hexagon session"):
        runtime.empty((4,), dtype=torch.float32, device="hexagon:0")
    with pytest.raises(RuntimeContractError):
        runtime.new_graph()
    runtime.synchronize("hexagon:0")
    assert runtime.stream_handle(runtime.current_stream()) == 0
