"""Mass-preserving calibration of role-local semantic class identity.

The module corrects only the distribution over the ten decision-useful
classes.  It cannot create semantic mass, consume a scene identifier, or
change geometric support.  A zero-initialized module is therefore an identity
map, while a fitted module can use the full 16-class observation to repair
systematic class confusions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


ROLE_COUNT = 3
SEMANTIC_CLASS_COUNT = 16
USEFUL_CLASS_START = 3
USEFUL_CLASS_COUNT = 10


@dataclass
class SemanticIdentityCalibrationOutput:
    """Calibrated useful-class evidence and audit invariants."""

    calibrated: torch.Tensor
    raw_useful_mass: torch.Tensor
    calibrated_useful_mass: torch.Tensor
    residual: torch.Tensor


class RoleConditionedSemanticIdentityCalibrator(nn.Module):
    """A bias-free ``3 x 16 x 10`` semantic identity residual.

    Inputs are role-pooled decision-time probabilities with shape
    ``[..., 3, 16]``.  The learned residual acts on the conditional class
    distribution and is bounded before projection back onto the original
    useful-class mass.  Inputs are detached so fitting this module cannot
    rewrite the visual encoder or the geometry branch.
    """

    schema = "role_conditioned_semantic_identity_calibrator.v1"

    def __init__(self, *, residual_bound: float = 0.5) -> None:
        super().__init__()
        bound = float(residual_bound)
        if not torch.isfinite(torch.tensor(bound)) or bound <= 0.0:
            raise ValueError("semantic identity residual bound must be positive")
        self.residual_bound = bound
        self.weight = nn.Parameter(
            torch.zeros(
                ROLE_COUNT,
                SEMANTIC_CLASS_COUNT,
                USEFUL_CLASS_COUNT,
            )
        )

    @property
    def parameter_count(self) -> int:
        return int(self.weight.numel())

    def forward(
        self,
        full_semantic: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> SemanticIdentityCalibrationOutput:
        full = torch.as_tensor(full_semantic).detach().to(
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        if full.dim() < 2 or tuple(full.shape[-2:]) != (
            ROLE_COUNT,
            SEMANTIC_CLASS_COUNT,
        ):
            raise ValueError("full semantic input must end in shape [3,16]")
        if not bool(torch.isfinite(full).all()) or bool(
            ((full < 0.0) | (full > 1.0)).any()
        ):
            raise ValueError("semantic identity input must lie in [0,1]")

        useful = full[
            ...,
            USEFUL_CLASS_START : USEFUL_CLASS_START + USEFUL_CLASS_COUNT,
        ]
        full_mass = full.sum(dim=-1, keepdim=True)
        useful_mass = useful.sum(dim=-1, keepdim=True)
        full_distribution = torch.where(
            full_mass > 0.0,
            full / full_mass.clamp_min(1.0e-12),
            torch.zeros_like(full),
        )
        useful_distribution = torch.where(
            useful_mass > 0.0,
            useful / useful_mass.clamp_min(1.0e-12),
            torch.zeros_like(useful),
        )
        raw_residual = torch.einsum(
            "...ri,rij->...rj", full_distribution, self.weight
        )
        residual = self.residual_bound * torch.tanh(
            raw_residual / self.residual_bound
        )
        projected = torch.clamp(useful_distribution + residual, min=0.0)
        projected_mass = projected.sum(dim=-1, keepdim=True)
        projected_distribution = torch.where(
            projected_mass > 0.0,
            projected / projected_mass.clamp_min(1.0e-12),
            useful_distribution,
        )
        calibrated = projected_distribution * useful_mass

        if valid_mask is not None:
            valid = torch.as_tensor(
                valid_mask,
                device=full.device,
                dtype=torch.bool,
            )
            if tuple(valid.shape) != tuple(full.shape[:-2]):
                raise ValueError("semantic identity valid mask does not align")
            calibrated = torch.where(
                valid[..., None, None], calibrated, torch.zeros_like(calibrated)
            )
            useful_mass = torch.where(
                valid[..., None, None], useful_mass, torch.zeros_like(useful_mass)
            )
            residual = torch.where(
                valid[..., None, None], residual, torch.zeros_like(residual)
            )

        calibrated_mass = calibrated.sum(dim=-1, keepdim=True)
        return SemanticIdentityCalibrationOutput(
            calibrated=calibrated,
            raw_useful_mass=useful_mass,
            calibrated_useful_mass=calibrated_mass,
            residual=residual,
        )


__all__ = [
    "ROLE_COUNT",
    "SEMANTIC_CLASS_COUNT",
    "USEFUL_CLASS_COUNT",
    "USEFUL_CLASS_START",
    "RoleConditionedSemanticIdentityCalibrator",
    "SemanticIdentityCalibrationOutput",
]
