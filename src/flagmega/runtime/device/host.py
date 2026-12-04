# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host (CPU) device family: the explicit CPU reference target of the runtime.

There are no streams, events or graphs: work is synchronous, so stream
selection and synchronization are no-ops and graph capture is unsupported."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, ContextManager

from flagmega.errors import RuntimeContractError
from flagmega.runtime.device.base import DeviceRuntime


class HostRuntime(DeviceRuntime):
    kind = "host"
    supports_graph_capture = False

    def is_available(self) -> bool:
        return True

    def device_scope(self, device: Any) -> ContextManager:
        return nullcontext()

    def current_device(self) -> Any:
        return "cpu"

    def device_properties(self, device: Any) -> Any:
        raise RuntimeContractError("The host device has no accelerator properties.")

    def device_capability(self, device: Any) -> tuple[int, int]:
        raise RuntimeContractError("The host device has no accelerator capability.")

    def device_name(self, device: Any = None) -> str:
        return "cpu"

    def current_stream(self, device: Any = None) -> Any:
        return None

    def default_stream(self, device: Any = None) -> Any:
        return None

    def external_stream(self, handle: int, device: Any = None) -> Any:
        return None

    def new_stream(self, device: Any = None, **kwargs) -> Any:
        return None

    def stream_scope(self, stream: Any) -> ContextManager:
        return nullcontext()

    def stream_handle(self, stream: Any) -> int:
        return 0

    def new_event(self, **kwargs) -> Any:
        raise RuntimeContractError("The host device has no events.")

    def synchronize(self, device: Any = None) -> None:
        return None

    def is_capturing(self) -> bool:
        return False

    def new_graph(self) -> Any:
        raise RuntimeContractError("The host device does not capture graphs.")

    def graph_capture(self, graph: Any, **kwargs) -> ContextManager:
        raise RuntimeContractError("The host device does not capture graphs.")

    def empty(self, shape, *, dtype: Any, device: Any) -> Any:
        import torch
        return torch.empty(shape, dtype=dtype, device=device)

    def device_address(self, tensor: Any) -> int:
        return tensor.data_ptr()

    def memory_allocated(self, device: Any = None) -> int:
        return 0

    def max_memory_allocated(self, device: Any = None) -> int:
        return 0


__all__ = ["HostRuntime"]
