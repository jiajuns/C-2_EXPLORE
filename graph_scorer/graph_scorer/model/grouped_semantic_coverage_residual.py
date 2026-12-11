"""Six-parameter physical-group semantic residual for Coverage Gain."""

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


SEMANTIC_PHYSICAL_GROUPS = {
    "transition": (3, 4, 5),
    "room_affordance": (6, 7, 8, 9, 10, 11, 12),
}
SEMANTIC_PHYSICAL_GROUP_NAMES = tuple(SEMANTIC_PHYSICAL_GROUPS)


@dataclass
class GroupedSemanticCoverageResidualOutput:
    grouped_features: torch.Tensor
    effective_residual_m2: torch.Tensor
    corrected_coverage_gain_m2: torch.Tensor
    valid_mask: torch.Tensor


def group_and_center_semantic_features(
    features: Any,
    valid_mask: Any,
) -> torch.Tensor:
    value = torch.as_tensor(features)
    valid = torch.as_tensor(valid_mask, device=value.device, dtype=torch.bool)
    if value.dim() != 4 or tuple(value.shape[-2:]) != (
        len(ROLE_CHANNELS),
        SEMANTIC_CLASS_COUNT,
    ):
        raise ValueError("grouped semantic input must have shape [N,M,3,16]")
    if tuple(valid.shape) != tuple(value.shape[:2]):
        raise ValueError("grouped semantic valid_mask must have shape [N,M]")
    if not value.is_floating_point():
        value = value.float()
    if not bool(torch.isfinite(value).all()) or bool(
        ((value < 0.0) | (value > 1.0)).any()
    ):
        raise ValueError("grouped semantic features must be finite in [0,1]")
    groups = []
    for indices in SEMANTIC_PHYSICAL_GROUPS.values():
        index = torch.tensor(indices, device=value.device, dtype=torch.long)
        groups.append(value.index_select(-1, index).sum(dim=-1))
    grouped = torch.stack(groups, dim=-1)
    gate = valid.to(dtype=grouped.dtype).unsqueeze(-1).unsqueeze(-1)
    count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (grouped * gate).sum(dim=1, keepdim=True) / count
    return (grouped - mean) * gate


class GroupedSemanticCoverageResidualHead(nn.Module):
    """Three decision roles by two physically declared semantic masses."""

    schema = "grouped_semantic_coverage_residual_head.v1"

    def __init__(self, *, residual_bound_m2: float = 1.0) -> None:
        super().__init__()
        bound = float(residual_bound_m2)
        if not math.isfinite(bound) or bound <= 0.0:
            raise ValueError("residual_bound_m2 must be finite and positive")
        self.residual_bound_m2 = bound
        self.weight = nn.Parameter(
            torch.zeros(len(ROLE_CHANNELS), len(SEMANTIC_PHYSICAL_GROUPS))
        )

    @property
    def parameter_count(self) -> int:
        return int(self.weight.numel())

    def contract(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "parameter_count": self.parameter_count,
            "roles": [name for name, _, _ in ROLE_CHANNELS],
            "physical_groups": {
                name: list(indices)
                for name, indices in SEMANTIC_PHYSICAL_GROUPS.items()
            },
            "excluded_classes": [0, 1, 2, 13, 14, 15],
            "bias": False,
            "candidate_row_centered": True,
            "residual_bound_m2": float(self.residual_bound_m2),
            "mutated_consequence": "coverage_gain_only",
        }

    def forward(
        self,
        base_coverage_gain_m2: Any,
        semantic_features: Any,
        valid_mask: Any,
    ) -> GroupedSemanticCoverageResidualOutput:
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
        grouped = group_and_center_semantic_features(features, valid)
        raw = torch.einsum("nmrq,rq->nm", grouped, self.weight)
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
        return GroupedSemanticCoverageResidualOutput(
            grouped_features=grouped,
            effective_residual_m2=effective,
            corrected_coverage_gain_m2=base + effective,
            valid_mask=valid,
        )


__all__ = [
    "GroupedSemanticCoverageResidualHead",
    "GroupedSemanticCoverageResidualOutput",
    "SEMANTIC_PHYSICAL_GROUPS",
    "SEMANTIC_PHYSICAL_GROUP_NAMES",
    "group_and_center_semantic_features",
]
