"""Bounded Coverage Gain residual for recall-calibrated useful semantics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn

from graph_scorer.model.role_local_semantic_calibrator import ROLE_CHANNELS
from graph_scorer.model.semantic_identity_calibrator import USEFUL_CLASS_COUNT


ROLE_COUNT = len(ROLE_CHANNELS)
TRANSITION_USEFUL_COUNT = 3
WITHIN_GROUP_CLASS_PERMUTATION = (1, 2, 0, 4, 5, 6, 7, 8, 9, 3)


def _validated_features(features: Any, valid_mask: Any) -> tuple[torch.Tensor, torch.Tensor]:
    value = torch.as_tensor(features)
    if not value.is_floating_point():
        value = value.float()
    valid = torch.as_tensor(valid_mask, device=value.device, dtype=torch.bool)
    if value.dim() != 4 or tuple(value.shape[-2:]) != (
        ROLE_COUNT,
        USEFUL_CLASS_COUNT,
    ):
        raise ValueError("recall-conditioned semantics must have shape [N,M,3,10]")
    if tuple(valid.shape) != tuple(value.shape[:2]):
        raise ValueError("recall-conditioned valid_mask must have shape [N,M]")
    if not bool(torch.isfinite(value).all()) or bool(
        ((value < 0.0) | (value > 1.0)).any()
    ):
        raise ValueError("recall-conditioned semantics must be finite in [0,1]")
    return value, valid


def row_center_useful_semantics(features: Any, valid_mask: Any) -> torch.Tensor:
    """Center each role/class across legal candidates in the same robot row."""

    value, valid = _validated_features(features, valid_mask)
    gate = valid.to(dtype=value.dtype).unsqueeze(-1).unsqueeze(-1)
    count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (value * gate).sum(dim=1, keepdim=True) / count
    return (value - mean) * gate


def estimate_role_class_prior(features: Any, valid_mask: Any) -> torch.Tensor:
    """Estimate a train-only class prior independently for each spatial role."""

    value, valid = _validated_features(features, valid_mask)
    gate = valid.to(dtype=value.dtype).unsqueeze(-1).unsqueeze(-1)
    mass = (value * gate).sum(dim=(0, 1))
    total = mass.sum(dim=-1, keepdim=True)
    fallback = torch.full_like(mass, 1.0 / USEFUL_CLASS_COUNT)
    return torch.where(total > 0.0, mass / total.clamp_min(1.0e-12), fallback)


def same_mass_semantic_control(features: Any, role_class_prior: Any) -> torch.Tensor:
    """Preserve every candidate/role useful mass but erase class composition."""

    value = torch.as_tensor(features)
    if not value.is_floating_point():
        value = value.float()
    prior = torch.as_tensor(
        role_class_prior, device=value.device, dtype=value.dtype
    )
    if value.dim() != 4 or tuple(value.shape[-2:]) != (
        ROLE_COUNT,
        USEFUL_CLASS_COUNT,
    ):
        raise ValueError("same-mass semantics must have shape [N,M,3,10]")
    if tuple(prior.shape) != (ROLE_COUNT, USEFUL_CLASS_COUNT):
        raise ValueError("same-mass role prior must have shape [3,10]")
    if not bool(torch.isfinite(prior).all()) or bool((prior < 0.0).any()):
        raise ValueError("same-mass role prior must be finite and non-negative")
    sums = prior.sum(dim=-1, keepdim=True)
    if not torch.allclose(sums, torch.ones_like(sums), rtol=0.0, atol=1.0e-6):
        raise ValueError("same-mass role prior must sum to one")
    return value.sum(dim=-1, keepdim=True) * prior.view(
        1, 1, ROLE_COUNT, USEFUL_CLASS_COUNT
    )


def class_permuted_semantic_control(features: Any) -> torch.Tensor:
    """Apply a fixed permutation within transition and room class groups."""

    value = torch.as_tensor(features)
    if value.dim() != 4 or tuple(value.shape[-2:]) != (
        ROLE_COUNT,
        USEFUL_CLASS_COUNT,
    ):
        raise ValueError("class-permuted semantics must have shape [N,M,3,10]")
    index = torch.tensor(
        WITHIN_GROUP_CLASS_PERMUTATION,
        device=value.device,
        dtype=torch.long,
    )
    return value.index_select(-1, index)


@dataclass
class RecallConditionedSemanticCoverageResidualOutput:
    centered_semantics: torch.Tensor
    effective_residual_m2: torch.Tensor
    corrected_coverage_gain_m2: torch.Tensor
    valid_mask: torch.Tensor


class RecallConditionedSemanticCoverageResidualHead(nn.Module):
    """Thirty-parameter semantic correction to frozen v18 Coverage Gain."""

    schema = "recall_conditioned_semantic_coverage_residual_head.v39"

    def __init__(self, *, residual_bound_m2: float = 0.1) -> None:
        super().__init__()
        bound = float(residual_bound_m2)
        if not math.isfinite(bound) or bound <= 0.0:
            raise ValueError("residual_bound_m2 must be finite and positive")
        self.residual_bound_m2 = bound
        self.weight = nn.Parameter(torch.zeros(ROLE_COUNT, USEFUL_CLASS_COUNT))

    @property
    def parameter_count(self) -> int:
        return int(self.weight.numel())

    def contract(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "parameter_count": self.parameter_count,
            "roles": [name for name, _, _ in ROLE_CHANNELS],
            "useful_class_count": USEFUL_CLASS_COUNT,
            "bias": False,
            "candidate_row_centered_input": True,
            "candidate_row_centered_output": True,
            "residual_bound_m2": self.residual_bound_m2,
            "mutated_consequence": "coverage_gain_only",
            "same_mass_control": True,
            "within_group_class_permutation": list(
                WITHIN_GROUP_CLASS_PERMUTATION
            ),
        }

    def forward(
        self,
        base_coverage_gain_m2: Any,
        calibrated_useful_semantics: Any,
        valid_mask: Any,
    ) -> RecallConditionedSemanticCoverageResidualOutput:
        base = torch.as_tensor(
            base_coverage_gain_m2,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        features = torch.as_tensor(
            calibrated_useful_semantics,
            device=self.weight.device,
            dtype=self.weight.dtype,
        ).detach()
        valid = torch.as_tensor(valid_mask, device=self.weight.device, dtype=torch.bool)
        if base.dim() != 2 or tuple(valid.shape) != tuple(base.shape):
            raise ValueError("base Coverage Gain and valid_mask must align as [N,M]")
        centered_features = row_center_useful_semantics(features, valid)
        raw = torch.einsum("nmrq,rq->nm", centered_features, self.weight)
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
        return RecallConditionedSemanticCoverageResidualOutput(
            centered_semantics=centered_features,
            effective_residual_m2=effective,
            corrected_coverage_gain_m2=base + effective,
            valid_mask=valid,
        )


__all__ = [
    "ROLE_COUNT",
    "TRANSITION_USEFUL_COUNT",
    "WITHIN_GROUP_CLASS_PERMUTATION",
    "RecallConditionedSemanticCoverageResidualHead",
    "RecallConditionedSemanticCoverageResidualOutput",
    "class_permuted_semantic_control",
    "estimate_role_class_prior",
    "row_center_useful_semantics",
    "same_mass_semantic_control",
]
