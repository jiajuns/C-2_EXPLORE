"""Small PyTorch compatibility seams shared by remote evidence scripts."""

from __future__ import annotations

from typing import Any

import torch


def load_full_torch_object(path: Any, *, map_location: Any = "cpu") -> Any:
    """Load an explicitly non-weights-only object across PyTorch releases.

    PyTorch 2.x accepts ``weights_only=False`` (and newer versions may change
    its default), while PyTorch 1.12 forwards the unknown keyword to its
    unpickler and raises ``TypeError``.  Retry only for that exact compatibility
    failure; all real deserialization errors remain fail-closed.
    """

    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError as error:
        if "weights_only" not in str(error):
            raise
        return torch.load(path, map_location=map_location)


__all__ = ["load_full_torch_object"]
