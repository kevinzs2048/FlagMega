# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA-compatible device family: NVIDIA, AMD ROCm (HIP behind ``torch.cuda``)
and Iluvatar COREX. Every method calls the ``torch.cuda`` function the runtime
used before this interface existed, with the same arguments."""

from __future__ import annotations

from typing import Any, ContextManager

from flagmega.runtime.device.base import DeviceRuntime


def _torch():
    import torch
    return torch


class CudaLikeRuntime(DeviceRuntime):
    kind = "cuda-like"
    supports_graph_capture = True

    def is_available(self) -> bool:
        return _torch().cuda.is_available()

    def device_scope(self, device: Any) -> ContextManager:
        return _torch().cuda.device(device)

    def current_device(self) -> Any:
        return _torch().cuda.current_device()

    def device_properties(self, device: Any) -> Any:
        return _torch().cuda.get_device_properties(device)

    def device_capability(self, device: Any) -> tuple[int, int]:
        return _torch().cuda.get_device_capability(device)

    def device_name(self, device: Any = None) -> str:
        return _torch().cuda.get_device_name(device)

    def current_stream(self, device: Any = None) -> Any:
        return _torch().cuda.current_stream(device)

    def default_stream(self, device: Any = None) -> Any:
        return _torch().cuda.default_stream(device)

    def external_stream(self, handle: int, device: Any = None) -> Any:
        return _torch().cuda.ExternalStream(handle, device=device)

    def new_stream(self, device: Any = None, **kwargs) -> Any:
        return _torch().cuda.Stream(device=device, **kwargs)

    def stream_scope(self, stream: Any) -> ContextManager:
        return _torch().cuda.stream(stream)

    def stream_handle(self, stream: Any) -> int:
        return int(stream.cuda_stream)

    def new_event(self, **kwargs) -> Any:
        return _torch().cuda.Event(**kwargs)

    def synchronize(self, device: Any = None) -> None:
        _torch().cuda.synchronize(device)

    def is_capturing(self) -> bool:
        return _torch().cuda.is_current_stream_capturing()

    def new_graph(self) -> Any:
        return _torch().cuda.CUDAGraph()

    def graph_capture(self, graph: Any, **kwargs) -> ContextManager:
        return _torch().cuda.graph(graph, **kwargs)

    def empty(self, shape, *, dtype: Any, device: Any) -> Any:
        return _torch().empty(shape, dtype=dtype, device=device)

    def device_address(self, tensor: Any) -> int:
        return tensor.data_ptr()

    def memory_allocated(self, device: Any = None) -> int:
        return _torch().cuda.memory_allocated(device)

    def max_memory_allocated(self, device: Any = None) -> int:
        return _torch().cuda.max_memory_allocated(device)


__all__ = ["CudaLikeRuntime"]
