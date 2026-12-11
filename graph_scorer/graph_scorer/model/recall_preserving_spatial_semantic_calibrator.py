"""Recall-preserving role-local calibration for predicted semantic tokens."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from graph_scorer.model.role_local_semantic_calibrator import (
    ROLE_CHANNELS,
    SEMANTIC_CLASS_COUNT,
)
from graph_scorer.model.semantic_identity_calibrator import (
    USEFUL_CLASS_COUNT,
    USEFUL_CLASS_START,
)
from graph_scorer.model.spatial_semantic_calibrator import (
    SPATIAL_STATISTIC_WIDTH,
)


SCHEMA = "recall_preserving_spatial_semantic_calibrator.v38"
ROLE_COUNT = len(ROLE_CHANNELS)


@dataclass
class RecallPreservingCalibrationOutput:
    raw_useful: torch.Tensor
    calibrated_useful: torch.Tensor
    bounded_residual: torch.Tensor
    raw_useful_mass: torch.Tensor
    calibrated_useful_mass: torch.Tensor
    total_semantic_evidence_mass: torch.Tensor
    recovered_useful_mass: torch.Tensor
    valid_mask: torch.Tensor


class RecallPreservingSpatialSemanticCalibrator(nn.Module):
    """Recover missed useful classes without exceeding observed semantic mass.

    The module consumes the deployed role-local P16 token and detached spatial
    statistics. It has no explicit bias and emits only a derived useful10
    token. Zero semantic content and invalid pairs remain exact zero. Unlike
    the v36 identity-only adapter, useful mass may increase by reallocating
    evidence currently assigned to structural/non-useful classes, but it can
    never exceed the original total P16 evidence mass in the same role.
    """

    def __init__(self, *, residual_bound: float = 0.25) -> None:
        super().__init__()
        bound = float(residual_bound)
        if not math.isfinite(bound) or bound <= 0.0 or bound > 1.0:
            raise ValueError("v38 residual bound must lie in (0,1]")
        self.residual_bound = bound
        self.weight = nn.Parameter(
            torch.zeros(
                ROLE_COUNT,
                SPATIAL_STATISTIC_WIDTH,
                USEFUL_CLASS_COUNT,
            )
        )
        self.register_buffer(
            "input_center",
            torch.zeros(ROLE_COUNT, SPATIAL_STATISTIC_WIDTH),
        )
        self.register_buffer(
            "input_scale",
            torch.ones(ROLE_COUNT, SPATIAL_STATISTIC_WIDTH),
        )

    @property
    def parameter_count(self) -> int:
        return int(self.weight.numel())

    def set_standardization(self, center: Any, scale: Any) -> None:
        resolved_center = torch.as_tensor(
            center, device=self.input_center.device, dtype=self.input_center.dtype
        )
        resolved_scale = torch.as_tensor(
            scale, device=self.input_scale.device, dtype=self.input_scale.dtype
        )
        expected = (ROLE_COUNT, SPATIAL_STATISTIC_WIDTH)
        if tuple(resolved_center.shape) != expected or tuple(
            resolved_scale.shape
        ) != expected:
            raise ValueError("v38 standardization must have shape [3,102]")
        if not bool(torch.isfinite(resolved_center).all()) or not bool(
            torch.isfinite(resolved_scale).all()
        ):
            raise ValueError("v38 standardization must be finite")
        if bool((resolved_scale <= 0.0).any()):
            raise ValueError("v38 input scale must be positive")
        with torch.no_grad():
            self.input_center.copy_(resolved_center)
            self.input_scale.copy_(resolved_scale)

    def forward(
        self,
        statistics: torch.Tensor,
        raw_full_semantic: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> RecallPreservingCalibrationOutput:
        value = torch.as_tensor(statistics).detach().to(
            device=self.weight.device, dtype=self.weight.dtype
        )
        full = torch.as_tensor(raw_full_semantic).detach().to(
            device=self.weight.device, dtype=self.weight.dtype
        )
        if tuple(value.shape[-2:]) != (
            ROLE_COUNT,
            SPATIAL_STATISTIC_WIDTH,
        ):
            raise ValueError("v38 spatial statistics must end in [3,102]")
        if tuple(full.shape) != tuple(value.shape[:-1]) + (
            SEMANTIC_CLASS_COUNT,
        ):
            raise ValueError("v38 full semantic token is not aligned")
        if not bool(torch.isfinite(value).all()) or not bool(
            torch.isfinite(full).all()
        ):
            raise ValueError("v38 calibration inputs must be finite")
        if bool(((full < 0.0) | (full > 1.0)).any()):
            raise ValueError("v38 full semantic token must lie in [0,1]")

        pair_shape = value.shape[:-2]
        if valid_mask is None:
            valid = torch.ones(pair_shape, dtype=torch.bool, device=value.device)
        else:
            valid = torch.as_tensor(
                valid_mask, device=value.device, dtype=torch.bool
            )
            if tuple(valid.shape) != tuple(pair_shape):
                raise ValueError("v38 valid mask is not aligned")

        raw_useful = full[
            ...,
            USEFUL_CLASS_START : USEFUL_CLASS_START + USEFUL_CLASS_COUNT,
        ]
        total_mass = full.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        raw_useful_mass = raw_useful.sum(dim=-1, keepdim=True)
        content_present = total_mass > 0.0
        role_valid = valid[..., None, None] & content_present

        standardized = (value - self.input_center) / self.input_scale.clamp_min(
            1.0e-6
        )
        raw_residual = torch.einsum(
            "...ri,rij->...rj", standardized, self.weight
        )
        bounded_residual = self.residual_bound * torch.tanh(
            raw_residual / self.residual_bound
        )
        bounded_residual = torch.where(
            role_valid, bounded_residual, torch.zeros_like(bounded_residual)
        )
        candidate = torch.clamp(raw_useful + bounded_residual, 0.0, 1.0)
        candidate_mass = candidate.sum(dim=-1, keepdim=True)
        projection_scale = torch.minimum(
            torch.ones_like(candidate_mass),
            total_mass / candidate_mass.clamp_min(1.0e-12),
        )
        calibrated = candidate * projection_scale
        calibrated = torch.where(
            role_valid, calibrated, torch.zeros_like(calibrated)
        )
        calibrated_mass = calibrated.sum(dim=-1, keepdim=True)
        recovered_mass = (calibrated_mass - raw_useful_mass).clamp_min(0.0)
        raw_useful = torch.where(
            role_valid, raw_useful, torch.zeros_like(raw_useful)
        )
        raw_useful_mass = torch.where(
            role_valid, raw_useful_mass, torch.zeros_like(raw_useful_mass)
        )
        total_mass = torch.where(
            role_valid, total_mass, torch.zeros_like(total_mass)
        )

        if bool((calibrated_mass > total_mass + 1.0e-6).any()):
            raise RuntimeError("v38 calibrated useful mass exceeded P16 evidence")
        return RecallPreservingCalibrationOutput(
            raw_useful=raw_useful,
            calibrated_useful=calibrated,
            bounded_residual=bounded_residual,
            raw_useful_mass=raw_useful_mass,
            calibrated_useful_mass=calibrated_mass,
            total_semantic_evidence_mass=total_mass,
            recovered_useful_mass=recovered_mass,
            valid_mask=valid,
        )

    def audit_state(self) -> Mapping[str, Any]:
        return {
            "schema": SCHEMA,
            "parameter_count": self.parameter_count,
            "bias_trainable": False,
            "residual_bound": self.residual_bound,
            "role_count": ROLE_COUNT,
            "statistic_width": SPATIAL_STATISTIC_WIDTH,
            "semantic_class_count": SEMANTIC_CLASS_COUNT,
            "useful_class_start": USEFUL_CLASS_START,
            "useful_class_count": USEFUL_CLASS_COUNT,
            "mass_policy": (
                "useful mass may recover from non-useful P16 evidence but cannot "
                "exceed same-role total P16 evidence"
            ),
            "zero_content_exact_zero": True,
            "invalid_pair_exact_zero": True,
        }


__all__ = [
    "RecallPreservingCalibrationOutput",
    "RecallPreservingSpatialSemanticCalibrator",
    "ROLE_COUNT",
    "SCHEMA",
]
