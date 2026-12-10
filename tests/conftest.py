# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Suite-wide selection rules.

Two environment facts decide whether a test can run:

* the FlagTree backend the installed wheel was built for (``nvidia`` or
  ``amd``), and
* whether the temporary filesystem supports reflink (``FICLONE``).

Tests that only work on one backend carry ``pytest.mark.nvidia`` /
``pytest.mark.amd``; tests that need real reflinks carry
``pytest.mark.requires_reflink``. Both are skipped here when the environment
does not satisfy them, so one test command works on every runner.
"""

from __future__ import annotations

import tempfile

import pytest

_BACKENDS = ("nvidia", "amd")
_FICLONE = 0x40049409

_reflink: bool | None = None


def active_backend() -> str:
    """The backend of the installed FlagTree wheel, or '' when unknown."""
    try:
        from triton._flagtree_backend import FLAGTREE_BACKEND
    except Exception:  # noqa: BLE001 - a missing wheel is not a collection error
        FLAGTREE_BACKEND = ""
    if FLAGTREE_BACKEND:
        return FLAGTREE_BACKEND
    try:
        import torch
    except ImportError:
        return ""
    return "amd" if torch.version.hip else "nvidia"


def reflink_supported() -> bool:
    """True when the pytest temp filesystem supports file reflinks."""
    global _reflink
    if _reflink is None:
        try:
            import fcntl
        except ImportError:
            _reflink = False
            return False
        import os

        with tempfile.TemporaryDirectory(prefix="flagmega-reflink-") as directory:
            source = os.path.join(directory, "source")
            target = os.path.join(directory, "target")
            with open(source, "wb") as handle:
                handle.write(b"reflink-probe")
            with open(target, "wb"):
                pass
            try:
                with open(source, "rb") as src, open(target, "r+b") as dst:
                    fcntl.ioctl(dst.fileno(), _FICLONE, src.fileno())
            except OSError:
                _reflink = False
            else:
                _reflink = True
    return _reflink


def flagcx_available() -> bool:
    """True when the FlagTree wheel can resolve FlagCX device calls."""
    try:
        from triton.backends.nvidia.distributed import Distributed
    except Exception:  # noqa: BLE001 - a non-NVIDIA wheel has no distributed module
        return False
    try:
        return bool(Distributed().is_available)
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(config, items):
    backend = active_backend()
    for item in items:
        for other in _BACKENDS:
            if other != backend and item.get_closest_marker(other):
                item.add_marker(pytest.mark.skip(reason=f"requires the {other} FlagTree backend"))
                break
        else:
            if item.get_closest_marker("requires_reflink") and not reflink_supported():
                item.add_marker(pytest.mark.skip(reason="filesystem does not support reflinks"))
            elif item.get_closest_marker("requires_flagcx") and not flagcx_available():
                item.add_marker(pytest.mark.skip(reason="FlagCX distributed runtime is not installed"))
