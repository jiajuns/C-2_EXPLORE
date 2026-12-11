"""Read-only runtime identity for controlled rollout campaigns."""

from __future__ import annotations

import os
import platform
from importlib import metadata
from typing import Any, Dict


def runtime_environment_identity() -> Dict[str, Any]:
    """Return package/backend versions that can affect rollout numerics."""

    import numpy as np
    import torch
    import torch_geometric
    import torch_geometric.typing as pyg_typing

    return {
        "schema": "strict_r3_runtime_environment.v1",
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "torch": str(torch.__version__),
        "torch_cuda_build": torch.version.cuda,
        "torch_cudnn": (
            None
            if not torch.backends.cudnn.is_available()
            else int(torch.backends.cudnn.version())
        ),
        "torch_geometric": str(torch_geometric.__version__),
        "scipy": metadata.version("scipy"),
        "pyg_with_pyg_lib": bool(getattr(pyg_typing, "WITH_PYG_LIB", False)),
        "pyg_with_torch_scatter": bool(
            getattr(pyg_typing, "WITH_TORCH_SCATTER", False)
        ),
        "pyg_with_torch_sparse": bool(
            getattr(pyg_typing, "WITH_TORCH_SPARSE", False)
        ),
        "python_no_user_site": os.environ.get("PYTHONNOUSERSITE"),
    }
