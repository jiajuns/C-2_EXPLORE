"""Pre-aggregation spatial statistics for semantic identity calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from graph_scorer.model.semantic_affordance_token import (
    _rgb_visibility,
    _unit_gain_patch,
    _valid_mask,
    build_affordance_role_masks,
)
from graph_scorer.model.semantic_identity_calibrator import (
    ROLE_COUNT,
    SEMANTIC_CLASS_COUNT,
    USEFUL_CLASS_COUNT,
)
from graph_scorer.model.role_local_semantic_calibrator import (
    ROLE_CHANNELS,
    build_role_local_semantic_masks,
    extract_role_local_semantic_features,
)


VISUAL_FEATURE_COUNT = 16
CONTENT_STATISTIC_COUNT = 3  # mean, standard deviation, maximum
SCALAR_STATISTIC_COUNT = 6
SPATIAL_STATISTIC_WIDTH = (
    SEMANTIC_CLASS_COUNT * CONTENT_STATISTIC_COUNT
    + VISUAL_FEATURE_COUNT * CONTENT_STATISTIC_COUNT
    + SCALAR_STATISTIC_COUNT
)


@dataclass
class SpatialSemanticCalibrationOutput:
    calibrated: torch.Tensor
    raw_useful_mass: torch.Tensor
    calibrated_useful_mass: torch.Tensor
    residual: torch.Tensor


def _masked_role_statistics(
    content: torch.Tensor,
    *,
    support: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-role mean/std/max and supported-cell count."""

    if content.dim() != 5 or support.dim() != 5:
        raise ValueError("spatial statistic tensors must be five-dimensional")
    if tuple(content.shape[:2]) != tuple(support.shape[:2]) or tuple(
        content.shape[-2:]
    ) != tuple(support.shape[-2:]):
        raise ValueError("spatial statistic content/support are not aligned")
    mask = support.to(device=content.device, dtype=content.dtype)
    count = mask.sum(dim=(-2, -1))
    total = torch.einsum("nmchw,nmrhw->nmrc", content, mask)
    mean = total / count.unsqueeze(-1).clamp_min(1.0)
    second = torch.einsum("nmchw,nmrhw->nmrc", content.square(), mask)
    second = second / count.unsqueeze(-1).clamp_min(1.0)
    standard_deviation = torch.sqrt(torch.clamp(second - mean.square(), min=0.0))

    expanded = content[:, :, None].expand(
        -1, -1, int(support.shape[2]), -1, -1, -1
    )
    expanded_mask = support[:, :, :, None].bool()
    maximum = expanded.masked_fill(~expanded_mask, float("-inf")).amax(
        dim=(-2, -1)
    )
    present = count > 0.0
    mean = torch.where(present.unsqueeze(-1), mean, torch.zeros_like(mean))
    standard_deviation = torch.where(
        present.unsqueeze(-1), standard_deviation, torch.zeros_like(standard_deviation)
    )
    maximum = torch.where(
        present.unsqueeze(-1), maximum, torch.zeros_like(maximum)
    )
    return mean, standard_deviation, maximum, count


def extract_role_spatial_semantic_statistics(
    semantic_patch: Any,
    feature_patch: Any,
    rgb_availability: Any,
    semantic_confidence: Any,
    gain_path_patch: Any,
    patch_valid_mask: Any,
    *,
    patch_resolution_m: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a causal ``[..., 3, 102]`` pre-aggregation statistic token."""

    semantic = torch.as_tensor(semantic_patch)
    feature = torch.as_tensor(feature_patch)
    if semantic.dim() != 5 or int(semantic.shape[2]) != SEMANTIC_CLASS_COUNT + 1:
        raise ValueError("semantic_patch must contain P16 plus entropy")
    if feature.dim() != 5 or int(feature.shape[2]) != VISUAL_FEATURE_COUNT:
        raise ValueError("feature_patch must contain 16 frozen channels")
    if tuple(feature.shape[:2]) != tuple(semantic.shape[:2]) or tuple(
        feature.shape[-2:]
    ) != tuple(semantic.shape[-2:]):
        raise ValueError("feature and semantic patches are not aligned")
    probability = semantic[:, :, :SEMANTIC_CLASS_COUNT].to(torch.float32)
    entropy = semantic[:, :, SEMANTIC_CLASS_COUNT :].to(torch.float32)
    feature = feature.to(device=probability.device, dtype=torch.float32)
    confidence = torch.as_tensor(
        semantic_confidence, device=probability.device, dtype=torch.float32
    )
    expected_scalar = (
        int(probability.shape[0]),
        int(probability.shape[1]),
        1,
        int(probability.shape[-2]),
        int(probability.shape[-1]),
    )
    if tuple(confidence.shape) != expected_scalar:
        raise ValueError("semantic confidence is not crop-aligned")
    gain = _unit_gain_patch(gain_path_patch).to(probability.device)
    valid = _valid_mask(
        patch_valid_mask,
        pair_shape=(int(probability.shape[0]), int(probability.shape[1])),
    ).to(probability.device)
    visible = _rgb_visibility(rgb_availability, reference=probability)
    roles = build_affordance_role_masks(
        gain,
        patch_resolution_m=float(patch_resolution_m),
    ).to(probability.device)
    supported_roles = roles.bool() & visible

    probability_stats = _masked_role_statistics(
        probability, support=supported_roles
    )
    feature_stats = _masked_role_statistics(feature, support=supported_roles)
    entropy_stats = _masked_role_statistics(entropy, support=supported_roles)
    confidence_stats = _masked_role_statistics(
        confidence, support=supported_roles
    )
    count = probability_stats[3]
    role_area = roles.sum(dim=(-2, -1))
    visible_fraction = count / role_area.clamp_min(1.0)
    normalized_log_count = torch.log1p(count) / math.log1p(
        int(probability.shape[-2]) * int(probability.shape[-1])
    )
    statistics = torch.cat(
        (
            probability_stats[0],
            probability_stats[1],
            probability_stats[2],
            feature_stats[0],
            feature_stats[1],
            feature_stats[2],
            entropy_stats[0],
            entropy_stats[1],
            confidence_stats[0],
            confidence_stats[1],
            visible_fraction.unsqueeze(-1),
            normalized_log_count.unsqueeze(-1),
        ),
        dim=-1,
    )
    if int(statistics.shape[-1]) != SPATIAL_STATISTIC_WIDTH:
        raise RuntimeError("spatial semantic statistic width drifted")
    if not bool(torch.isfinite(statistics).all()):
        raise RuntimeError("spatial semantic statistics are non-finite")
    statistics = torch.where(
        valid[..., None, None], statistics, torch.zeros_like(statistics)
    )
    return statistics, valid


def extract_role_local_spatial_semantic_statistics(
    semantic_patch: Any,
    feature_patch: Any,
    semantic_availability: Any,
    semantic_confidence: Any,
    gain_path_patch: Any,
    patch_valid_mask: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build spatial statistics under the exact v35 role-token masks."""

    semantic = torch.as_tensor(semantic_patch)
    feature = torch.as_tensor(feature_patch)
    if semantic.dim() != 5 or int(semantic.shape[2]) != SEMANTIC_CLASS_COUNT + 1:
        raise ValueError("semantic_patch must contain P16 plus entropy")
    if feature.dim() != 5 or int(feature.shape[2]) != VISUAL_FEATURE_COUNT:
        raise ValueError("feature_patch must contain 16 frozen channels")
    if tuple(feature.shape[:2]) != tuple(semantic.shape[:2]) or tuple(
        feature.shape[-2:]
    ) != tuple(semantic.shape[-2:]):
        raise ValueError("feature and semantic patches are not aligned")
    probability = semantic[:, :, :SEMANTIC_CLASS_COUNT].to(torch.float32)
    entropy = semantic[:, :, SEMANTIC_CLASS_COUNT :].to(torch.float32)
    feature = feature.to(device=probability.device, dtype=torch.float32)
    availability = torch.as_tensor(
        semantic_availability, device=probability.device, dtype=torch.float32
    )
    confidence = torch.as_tensor(
        semantic_confidence, device=probability.device, dtype=torch.float32
    )
    expected_scalar = (
        int(probability.shape[0]),
        int(probability.shape[1]),
        1,
        int(probability.shape[-2]),
        int(probability.shape[-1]),
    )
    if tuple(availability.shape) != expected_scalar or tuple(
        confidence.shape
    ) != expected_scalar:
        raise ValueError("semantic support tensors are not crop-aligned")
    gain = torch.as_tensor(
        gain_path_patch, device=probability.device, dtype=torch.float32
    )
    if tuple(gain.shape[:2]) != tuple(probability.shape[:2]) or tuple(
        gain.shape[-2:]
    ) != tuple(probability.shape[-2:]):
        raise ValueError("gain_path_patch does not align with semantic_patch")
    valid = _valid_mask(
        patch_valid_mask,
        pair_shape=(int(probability.shape[0]), int(probability.shape[1])),
    ).to(probability.device)
    deployed_token, deployed_valid = extract_role_local_semantic_features(
        semantic,
        availability,
        confidence,
        gain,
        valid,
    )
    if not torch.equal(valid, deployed_valid):
        raise RuntimeError("role-local deployed token validity drifted")
    roles = build_role_local_semantic_masks(gain).to(probability.device)
    evidence = probability * availability * confidence

    probability_stats = _masked_role_statistics(evidence, support=roles)
    feature_stats = _masked_role_statistics(
        feature * availability, support=roles
    )
    entropy_stats = _masked_role_statistics(
        entropy * availability, support=roles
    )
    confidence_stats = _masked_role_statistics(
        confidence * availability, support=roles
    )
    availability_stats = _masked_role_statistics(availability, support=roles)
    role_mass = probability_stats[3]
    normalized_log_count = torch.log1p(role_mass) / math.log1p(
        int(probability.shape[-2]) * int(probability.shape[-1])
    )
    statistics = torch.cat(
        (
            deployed_token,
            probability_stats[1],
            probability_stats[2],
            feature_stats[0],
            feature_stats[1],
            feature_stats[2],
            entropy_stats[0],
            entropy_stats[1],
            confidence_stats[0],
            confidence_stats[1],
            availability_stats[0],
            normalized_log_count.unsqueeze(-1),
        ),
        dim=-1,
    )
    if tuple(statistics.shape[-2:]) != (
        len(ROLE_CHANNELS),
        SPATIAL_STATISTIC_WIDTH,
    ):
        raise RuntimeError("role-local spatial statistic layout drifted")
    if not bool(torch.isfinite(statistics).all()):
        raise RuntimeError("role-local spatial statistics are non-finite")
    statistics = torch.where(
        valid[..., None, None], statistics, torch.zeros_like(statistics)
    )
    return statistics, valid


class RoleConditionedSpatialSemanticCalibrator(nn.Module):
    """Bias-free standardized spatial-statistic identity residual."""

    schema = "role_conditioned_spatial_semantic_calibrator.v1"

    def __init__(self, *, residual_bound: float = 0.5) -> None:
        super().__init__()
        bound = float(residual_bound)
        if not math.isfinite(bound) or bound <= 0.0:
            raise ValueError("spatial semantic residual bound must be positive")
        self.residual_bound = bound
        self.weight = nn.Parameter(
            torch.zeros(ROLE_COUNT, SPATIAL_STATISTIC_WIDTH, USEFUL_CLASS_COUNT)
        )
        self.register_buffer(
            "input_center", torch.zeros(ROLE_COUNT, SPATIAL_STATISTIC_WIDTH)
        )
        self.register_buffer(
            "input_scale", torch.ones(ROLE_COUNT, SPATIAL_STATISTIC_WIDTH)
        )

    @property
    def parameter_count(self) -> int:
        return int(self.weight.numel())

    def forward(
        self,
        statistics: torch.Tensor,
        raw_useful: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> SpatialSemanticCalibrationOutput:
        value = torch.as_tensor(statistics).detach().to(
            device=self.weight.device, dtype=self.weight.dtype
        )
        raw = torch.as_tensor(raw_useful).detach().to(
            device=self.weight.device, dtype=self.weight.dtype
        )
        if tuple(value.shape[-2:]) != (ROLE_COUNT, SPATIAL_STATISTIC_WIDTH):
            raise ValueError("spatial semantic statistics must end in [3,102]")
        if tuple(raw.shape) != tuple(value.shape[:-1]) + (USEFUL_CLASS_COUNT,):
            raise ValueError("raw useful semantic token is not aligned")
        standardized = (value - self.input_center) / self.input_scale.clamp_min(1.0e-6)
        useful_mass = raw.sum(dim=-1, keepdim=True)
        useful_q = torch.where(
            useful_mass > 0.0,
            raw / useful_mass.clamp_min(1.0e-12),
            torch.zeros_like(raw),
        )
        raw_residual = torch.einsum("...ri,rij->...rj", standardized, self.weight)
        residual = self.residual_bound * torch.tanh(
            raw_residual / self.residual_bound
        )
        projected = torch.clamp(useful_q + residual, min=0.0)
        projected_mass = projected.sum(dim=-1, keepdim=True)
        projected_q = torch.where(
            projected_mass > 0.0,
            projected / projected_mass.clamp_min(1.0e-12),
            useful_q,
        )
        calibrated = projected_q * useful_mass
        if valid_mask is not None:
            valid = torch.as_tensor(
                valid_mask, device=value.device, dtype=torch.bool
            )
            if tuple(valid.shape) != tuple(value.shape[:-2]):
                raise ValueError("spatial semantic valid mask is not aligned")
            calibrated = torch.where(
                valid[..., None, None], calibrated, torch.zeros_like(calibrated)
            )
            useful_mass = torch.where(
                valid[..., None, None], useful_mass, torch.zeros_like(useful_mass)
            )
            residual = torch.where(
                valid[..., None, None], residual, torch.zeros_like(residual)
            )
        return SpatialSemanticCalibrationOutput(
            calibrated=calibrated,
            raw_useful_mass=useful_mass,
            calibrated_useful_mass=calibrated.sum(dim=-1, keepdim=True),
            residual=residual,
        )


__all__ = [
    "CONTENT_STATISTIC_COUNT",
    "SCALAR_STATISTIC_COUNT",
    "SPATIAL_STATISTIC_WIDTH",
    "VISUAL_FEATURE_COUNT",
    "RoleConditionedSpatialSemanticCalibrator",
    "SpatialSemanticCalibrationOutput",
    "extract_role_spatial_semantic_statistics",
    "extract_role_local_spatial_semantic_statistics",
]
