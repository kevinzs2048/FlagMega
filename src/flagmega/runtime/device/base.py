# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device runtime interface used by the FlagMega runtime and serving layers.

The runtime used to call ``torch.cuda`` directly. That works for every
CUDA-compatible stack (NVIDIA, AMD ROCm, Iluvatar COREX) because their PyTorch
builds expose the same ``torch.cuda`` API, but not for a device that PyTorch
does not model, such as a Qualcomm Hexagon DSP reached over FastRPC. Every
device interaction the runtime needs goes through this interface instead:
device and stream selection, synchronization, graph capture, properties,
memory statistics, and the allocation and addressing of the buffers handed to
generated code.

Implementations must be behavior-preserving adapters: the CUDA-like one calls
exactly the ``torch.cuda`` function each call site used before.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ContextManager


class DeviceRuntime(ABC):
    """Services of one device family. Methods take the same arguments as the
    ``torch.cuda`` functions they replace, so call sites change only the
    receiver."""

    #: Family name, e.g. ``"cuda-like"``, ``"host"``.
    kind: str = ""
    #: Whether the family records and replays launch graphs.
    supports_graph_capture: bool = False

    # Device selection and properties.
    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def device_scope(self, device: Any) -> ContextManager: ...

    @abstractmethod
    def current_device(self) -> Any: ...

    @abstractmethod
    def device_properties(self, device: Any) -> Any: ...

    @abstractmethod
    def device_capability(self, device: Any) -> tuple[int, int]: ...

    @abstractmethod
    def device_name(self, device: Any = None) -> str: ...

    # Streams and events.
    @abstractmethod
    def current_stream(self, device: Any = None) -> Any: ...

    @abstractmethod
    def default_stream(self, device: Any = None) -> Any: ...

    @abstractmethod
    def external_stream(self, handle: int, device: Any = None) -> Any: ...

    @abstractmethod
    def new_stream(self, device: Any = None, **kwargs) -> Any: ...

    @abstractmethod
    def stream_scope(self, stream: Any) -> ContextManager: ...

    @abstractmethod
    def stream_handle(self, stream: Any) -> int: ...

    @abstractmethod
    def new_event(self, **kwargs) -> Any: ...

    @abstractmethod
    def synchronize(self, device: Any = None) -> None: ...

    # Graph capture.
    @abstractmethod
    def is_capturing(self) -> bool: ...

    @abstractmethod
    def new_graph(self) -> Any: ...

    @abstractmethod
    def graph_capture(self, graph: Any, **kwargs) -> ContextManager: ...

    # Memory.
    @abstractmethod
    def empty(self, shape, *, dtype: Any, device: Any) -> Any:
        """A buffer the host can read and write as a ``torch.Tensor``."""

    @abstractmethod
    def device_address(self, tensor: Any) -> int:
        """The address generated code receives for ``tensor``'s storage."""

    @abstractmethod
    def memory_allocated(self, device: Any = None) -> int: ...

    @abstractmethod
    def max_memory_allocated(self, device: Any = None) -> int: ...


__all__ = ["DeviceRuntime"]
