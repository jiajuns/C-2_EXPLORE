"""Low-capacity semantic residual for a frozen physical Coverage Gain head."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn

from graph_scorer.model.role_local_semantic_calibrator import (
    ROLE_CHANNELS,
    SEMANTIC_CLASS_COUNT,
)


SEMANTIC_COVERAGE_FEATURE_COUNT = len(ROLE_CHANNELS) * SEMANTIC_CLASS_COUNT


@dataclass
class SemanticCoverageResidualOutput:
    raw_residual_m2: torch.Tensor
    effective_residual_m2: torch.Tensor
    corrected_coverage_gain_m2: torch.Tensor
    valid_mask: torch.Tensor


def row_center_semantic_features(
    features: Any,
    valid_mask: Any,
) -> torch.Tensor:
    """Flatten and center 3x16 features over legal candidates per robot."""

    value = torch.as_tensor(features)
    valid = torch.as_tensor(valid_mask, device=value.device, dtype=torch.bool)
    if value.dim() != 4 or tuple(value.shape[-2:]) != (
        len(ROLE_CHANNELS),
        SEMANTIC_CLASS_COUNT,
    ):
        raise ValueError("semantic coverage features must have shape [N,M,3,16]")
    if tuple(valid.shape) != tuple(value.shape[:2]):
        raise ValueError("semantic coverage valid_mask must have shape [N,M]")
    if not value.is_floating_point():
        value = value.float()
    if not bool(torch.isfinite(value).all()):
        raise ValueError("semantic coverage features must be finite")
    if bool(((value < 0.0) | (value > 1.0)).any()):
        raise ValueError("semantic coverage features must lie in [0,1]")
    flat = value.reshape(*value.shape[:2], SEMANTIC_COVERAGE_FEATURE_COUNT)
    gate = valid.to(dtype=flat.dtype).unsqueeze(-1)
    count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (flat * gate).sum(dim=1, keepdim=True) / count
    centered = (flat - mean) * gate
    return centered


class SemanticCoverageResidualHead(nn.Module):
    """A bias-free 48-weight, row-centered residual in physical square metres."""

    schema = "semantic_coverage_residual_head.v1"

    def __init__(self, *, residual_bound_m2: float = 1.0) -> None:
        super().__init__()
        bound = float(residual_bound_m2)
        if not math.isfinite(bound) or bound <= 0.0:
            raise ValueError("residual_bound_m2 must be finite and positive")
        self.residual_bound_m2 = bound
        self.weight = nn.Parameter(
            torch.zeros(len(ROLE_CHANNELS), SEMANTIC_CLASS_COUNT)
        )

    @property
    def parameter_count(self) -> int:
        return int(self.weight.numel())

    def contract(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "parameter_count": self.parameter_count,
            "parameterization": "bias_free_3x16_linear_tanh",
            "input": "detach(P16*availability*confidence)_by_decision_role",
            "output_unit": "m2",
            "residual_bound_m2": float(self.residual_bound_m2),
            "candidate_row_centered": True,
            "invalid_output_exact_zero": True,
            "mutated_consequence": "coverage_gain_only",
        }

    def forward(
        self,
        base_coverage_gain_m2: Any,
        semantic_features: Any,
        valid_mask: Any,
    ) -> SemanticCoverageResidualOutput:
        base = torch.as_tensor(
            base_coverage_gain_m2,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        valid = torch.as_tensor(
            valid_mask,
            device=self.weight.device,
            dtype=torch.bool,
        )
        if base.dim() != 2 or tuple(valid.shape) != tuple(base.shape):
            raise ValueError("base coverage and valid_mask must align as [N,M]")
        features = torch.as_tensor(
            semantic_features,
            device=self.weight.device,
            dtype=self.weight.dtype,
        ).detach()
        centered = row_center_semantic_features(features, valid)
        raw = torch.einsum("nmf,f->nm", centered, self.weight.reshape(-1))
        bound = self.residual_bound_m2
        bounded = bound * torch.tanh(raw / bound)
        gate = valid.to(dtype=bounded.dtype)
        count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
        row_mean = (bounded * gate).sum(dim=1, keepdim=True) / count
        effective = (bounded - row_mean) * gate
        maximum = effective.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(
            bound / maximum.clamp_min(torch.finfo(effective.dtype).tiny),
            max=1.0,
        )
        effective = effective * scale
        return SemanticCoverageResidualOutput(
            raw_residual_m2=raw,
            effective_residual_m2=effective,
            corrected_coverage_gain_m2=base + effective,
            valid_mask=valid,
        )


__all__ = [
    "SEMANTIC_COVERAGE_FEATURE_COUNT",
    "SemanticCoverageResidualHead",
    "SemanticCoverageResidualOutput",
    "row_center_semantic_features",
]
