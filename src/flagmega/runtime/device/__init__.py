# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device runtime registry: map a device string to its runtime family.

``device_runtime("cuda:0")`` returns the CUDA-like family (NVIDIA, ROCm, COREX),
``device_runtime("cpu")`` the host family. A new accelerator registers its own
family for its device type with ``register_device_runtime``.
"""

from __future__ import annotations

from typing import Any, Callable

from flagmega.errors import RuntimeContractError
from flagmega.runtime.device.base import DeviceRuntime
from flagmega.runtime.device.cuda_like import CudaLikeRuntime
from flagmega.runtime.device.host import HostRuntime

_FACTORIES: dict[str, Callable[[], DeviceRuntime]] = {}
_INSTANCES: dict[str, DeviceRuntime] = {}


def register_device_runtime(device_type: str, factory: Callable[[], DeviceRuntime]) -> None:
    if not device_type or device_type in _FACTORIES:
        raise ValueError(f"Device type {device_type!r} is empty or already registered.")
    _FACTORIES[device_type] = factory


def device_type_of(device: Any) -> str:
    """``"cuda"`` for ``"cuda:1"``, a ``torch.device`` or a CUDA index; ``"cpu"``
    for ``"cpu"``. ``None`` means the current CUDA device, as torch.cuda does."""

    if device is None or isinstance(device, int):
        return "cuda"
    text = str(getattr(device, "type", device))
    return text.split(":", 1)[0]


def device_runtime(device: Any) -> DeviceRuntime:
    kind = device_type_of(device)
    runtime = _INSTANCES.get(kind)
    if runtime is None:
        factory = _FACTORIES.get(kind)
        if factory is None:
            raise RuntimeContractError(
                f"No FlagMega device runtime is registered for device type {kind!r}; "
                f"known types: {sorted(_FACTORIES)}.")
        runtime = _INSTANCES[kind] = factory()
    return runtime


def _hexagon_runtime() -> DeviceRuntime:
    from flagmega.runtime.device.hexagon import HexagonRuntime
    return HexagonRuntime()


register_device_runtime("cuda", CudaLikeRuntime)
register_device_runtime("cpu", HostRuntime)
register_device_runtime("hexagon", _hexagon_runtime)

__all__ = ["DeviceRuntime", "CudaLikeRuntime", "HostRuntime", "device_runtime", "device_type_of",
           "register_device_runtime"]
