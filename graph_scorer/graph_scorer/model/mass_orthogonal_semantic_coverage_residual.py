"""Mass-orthogonal semantic identity residual for Coverage Gain.

The head intentionally exposes one scalar degree of freedom per spatial role.
It can use how the observed useful semantic mass is split between transition
and room classes, but it cannot use the amount of useful semantic mass itself.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn

from graph_scorer.model.grouped_semantic_coverage_residual import (
    SEMANTIC_PHYSICAL_GROUPS,
)
from graph_scorer.model.role_local_semantic_calibrator import (
    ROLE_CHANNELS,
    SEMANTIC_CLASS_COUNT,
)


TRANSITION_CLASS_INDICES = SEMANTIC_PHYSICAL_GROUPS["transition"]
ROOM_CLASS_INDICES = SEMANTIC_PHYSICAL_GROUPS["room_affordance"]


@dataclass
class MassOrthogonalSemanticCoverageResidualOutput:
    identity_contrast: torch.Tensor
    effective_residual_m2: torch.Tensor
    corrected_coverage_gain_m2: torch.Tensor
    valid_mask: torch.Tensor


def _validated_inputs(
    semantic_features: Any,
    valid_mask: Any,
    transition_fraction_by_role: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.as_tensor(semantic_features)
    valid = torch.as_tensor(valid_mask, device=features.device, dtype=torch.bool)
    fraction = torch.as_tensor(
        transition_fraction_by_role,
        device=features.device,
        dtype=features.dtype if features.is_floating_point() else torch.float32,
    )
    if features.dim() != 4 or tuple(features.shape[-2:]) != (
        len(ROLE_CHANNELS),
        SEMANTIC_CLASS_COUNT,
    ):
        raise ValueError("semantic identity input must have shape [N,M,3,16]")
    if tuple(valid.shape) != tuple(features.shape[:2]):
        raise ValueError("semantic identity valid_mask must have shape [N,M]")
    if tuple(fraction.shape) != (len(ROLE_CHANNELS),):
        raise ValueError("transition fraction must have shape [3]")
    if not features.is_floating_point():
        features = features.float()
    fraction = fraction.to(dtype=features.dtype)
    if not bool(torch.isfinite(features).all()) or bool(
        ((features < 0.0) | (features > 1.0)).any()
    ):
        raise ValueError("semantic identity features must be finite in [0,1]")
    if not bool(torch.isfinite(fraction).all()) or bool(
        ((fraction < 0.0) | (fraction > 1.0)).any()
    ):
        raise ValueError("transition fractions must be finite in [0,1]")
    return features, valid, fraction


def mass_orthogonal_identity_contrast(
    semantic_features: Any,
    valid_mask: Any,
    transition_fraction_by_role: Any,
) -> torch.Tensor:
    """Return row-centered ``transition - prior * useful_mass`` by role.

    A selected-mass control that allocates the same useful mass according to
    ``transition_fraction_by_role`` maps to exact zero before row centering.
    Consequently this feature cannot reward confidence/support magnitude.
    """

    features, valid, fraction = _validated_inputs(
        semantic_features,
        valid_mask,
        transition_fraction_by_role,
    )
    transition_index = torch.tensor(
        TRANSITION_CLASS_INDICES, device=features.device, dtype=torch.long
    )
    room_index = torch.tensor(
        ROOM_CLASS_INDICES, device=features.device, dtype=torch.long
    )
    transition = features.index_select(-1, transition_index).sum(dim=-1)
    room = features.index_select(-1, room_index).sum(dim=-1)
    useful_mass = transition + room
    contrast = transition - useful_mass * fraction.view(1, 1, -1)
    gate = valid.to(dtype=contrast.dtype).unsqueeze(-1)
    count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
    row_mean = (contrast * gate).sum(dim=1, keepdim=True) / count
    return (contrast - row_mean) * gate


def identity_weight_to_grouped_weight(
    weight: Any,
    transition_fraction_by_role: Any,
) -> torch.Tensor:
    """Map three identity coefficients to the equivalent 3x2 grouped head."""

    value = torch.as_tensor(weight)
    if not value.is_floating_point():
        value = value.float()
    fraction = torch.as_tensor(
        transition_fraction_by_role, device=value.device, dtype=value.dtype
    )
    if tuple(value.shape) != (len(ROLE_CHANNELS),):
        raise ValueError("identity weight must have shape [3]")
    if tuple(fraction.shape) != (len(ROLE_CHANNELS),):
        raise ValueError("transition fraction must have shape [3]")
    if not bool(torch.isfinite(value).all()) or not bool(
        torch.isfinite(fraction).all()
    ):
        raise ValueError("identity/grouped mapping inputs must be finite")
    if bool(((fraction < 0.0) | (fraction > 1.0)).any()):
        raise ValueError("transition fractions must lie in [0,1]")
    return torch.stack(
        (value * (1.0 - fraction), -value * fraction), dim=-1
    )


class MassOrthogonalSemanticCoverageResidualHead(nn.Module):
    """Three-parameter bounded semantic correction to Coverage Gain only."""

    schema = "mass_orthogonal_semantic_coverage_residual_head.v1"

    def __init__(self, *, residual_bound_m2: float = 0.1) -> None:
        super().__init__()
        bound = float(residual_bound_m2)
        if not math.isfinite(bound) or bound <= 0.0:
            raise ValueError("residual_bound_m2 must be finite and positive")
        self.residual_bound_m2 = bound
        self.weight = nn.Parameter(torch.zeros(len(ROLE_CHANNELS)))

    @property
    def parameter_count(self) -> int:
        return int(self.weight.numel())

    def contract(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "parameter_count": self.parameter_count,
            "roles": [name for name, _, _ in ROLE_CHANNELS],
            "transition_classes": list(TRANSITION_CLASS_INDICES),
            "room_classes": list(ROOM_CLASS_INDICES),
            "excluded_classes": [0, 1, 2, 13, 14, 15],
            "bias": False,
            "mass_orthogonal": True,
            "candidate_row_centered": True,
            "residual_bound_m2": float(self.residual_bound_m2),
            "mutated_consequence": "coverage_gain_only",
        }

    def forward(
        self,
        base_coverage_gain_m2: Any,
        semantic_features: Any,
        valid_mask: Any,
        transition_fraction_by_role: Any,
    ) -> MassOrthogonalSemanticCoverageResidualOutput:
        base = torch.as_tensor(
            base_coverage_gain_m2,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        valid = torch.as_tensor(
            valid_mask, device=self.weight.device, dtype=torch.bool
        )
        if base.dim() != 2 or tuple(valid.shape) != tuple(base.shape):
            raise ValueError("base coverage and valid_mask must align as [N,M]")
        features = torch.as_tensor(
            semantic_features,
            device=self.weight.device,
            dtype=self.weight.dtype,
        ).detach()
        contrast = mass_orthogonal_identity_contrast(
            features,
            valid,
            transition_fraction_by_role,
        )
        raw = torch.einsum("nmr,r->nm", contrast, self.weight)
        bound = self.residual_bound_m2
        bounded = bound * torch.tanh(raw / bound)
        gate = valid.to(dtype=bounded.dtype)
        count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
        centered = (
            bounded - (bounded * gate).sum(dim=1, keepdim=True) / count
        ) * gate
        maximum = centered.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(
            bound / maximum.clamp_min(torch.finfo(centered.dtype).tiny),
            max=1.0,
        )
        effective = centered * scale
        return MassOrthogonalSemanticCoverageResidualOutput(
            identity_contrast=contrast,
            effective_residual_m2=effective,
            corrected_coverage_gain_m2=base + effective,
            valid_mask=valid,
        )


__all__ = [
    "MassOrthogonalSemanticCoverageResidualHead",
    "MassOrthogonalSemanticCoverageResidualOutput",
    "ROOM_CLASS_INDICES",
    "TRANSITION_CLASS_INDICES",
    "identity_weight_to_grouped_weight",
    "mass_orthogonal_identity_contrast",
]
