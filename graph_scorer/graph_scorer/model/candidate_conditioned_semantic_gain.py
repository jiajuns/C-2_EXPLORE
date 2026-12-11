"""Candidate-conditioned semantic Coverage Gain predictor.

This module is the trainable student side of the v41 discovery protocol.  It
uses decision-time tensors only: the frozen pair representation, explicit
pair geometry/visibility, the causal gain-path patch, team context, and a
role-local predicted semantic token.  Privileged component IDs, rollout
after-state maps, teacher scores, scene IDs, and labels are deliberately not
part of the forward interface.

The prediction is a bounded correction in gain-fraction logit space.  The
returned Coverage Gain therefore always remains in ``[0, eligible_area]`` and
keeps its square-metre physical meaning.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


SCHEMA = "candidate_conditioned_semantic_gain_head.v41"
CONTROL_NAMES = ("feature", "same_mass", "full")


@dataclass(frozen=True)
class CandidateConditionedSemanticGainOutput:
    coverage_gain_m2: torch.Tensor
    eligible_area_m2: torch.Tensor
    base_fraction: torch.Tensor
    corrected_fraction: torch.Tensor
    fraction_logit_residual: torch.Tensor


def class_permuted_semantic_token(
    token: torch.Tensor,
    *,
    shift: int,
) -> torch.Tensor:
    """Cyclically permute class identity while preserving every role mass."""

    value = torch.as_tensor(token)
    if value.dim() < 2:
        raise ValueError("semantic token must end in [role,class]")
    class_count = int(value.shape[-1])
    if class_count <= 1:
        raise ValueError("semantic token must contain at least two classes")
    normalized_shift = int(shift) % class_count
    if normalized_shift == 0:
        raise ValueError("class permutation shift must be non-zero modulo width")
    return torch.roll(value, shifts=normalized_shift, dims=-1)


def same_mass_semantic_token(
    token: torch.Tensor,
    role_class_prior: torch.Tensor,
) -> torch.Tensor:
    """Remove class identity while preserving total mass in each spatial role."""

    value = torch.as_tensor(token)
    prior = torch.as_tensor(
        role_class_prior,
        device=value.device,
        dtype=value.dtype,
    )
    if value.dim() < 2 or tuple(value.shape[-2:]) != tuple(prior.shape):
        raise ValueError("semantic token and role-class prior do not align")
    if not bool(torch.isfinite(value).all()) or bool((value < 0.0).any()):
        raise ValueError("semantic token must be finite and non-negative")
    if not bool(torch.isfinite(prior).all()) or bool((prior < 0.0).any()):
        raise ValueError("role-class prior must be finite and non-negative")
    row_sum = prior.sum(dim=-1, keepdim=True)
    if bool((row_sum <= 0.0).any()):
        raise ValueError("every role-class prior row must have positive mass")
    normalized = prior / row_sum
    return value.sum(dim=-1, keepdim=True) * normalized


def semantic_token_for_control(
    token: torch.Tensor,
    *,
    control: str,
    valid_mask: Optional[torch.Tensor] = None,
    role_class_prior: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply one predeclared capacity-matched semantic intervention."""

    value = torch.as_tensor(token)
    name = str(control)
    if name == "feature":
        result = torch.zeros_like(value)
    elif name == "same_mass":
        if role_class_prior is None:
            raise ValueError("same_mass control requires a train-only prior")
        result = same_mass_semantic_token(value, role_class_prior)
    elif name == "full":
        result = value
    else:
        raise ValueError(f"unsupported semantic control: {name}")
    if valid_mask is not None:
        valid = torch.as_tensor(
            valid_mask,
            device=result.device,
            dtype=torch.bool,
        )
        if tuple(valid.shape) != tuple(result.shape[:-2]):
            raise ValueError("semantic valid mask does not align with token")
        result = torch.where(
            valid[..., None, None], result, torch.zeros_like(result)
        )
    return result


class CandidateConditionedSemanticGainHead(nn.Module):
    """Predict a physically bounded Coverage Gain for every candidate pair."""

    def __init__(
        self,
        *,
        score_dim: int,
        geometry_dim: int = 8,
        visibility_dim: int = 14,
        team_context_dim: int = 8,
        patch_channels: int = 10,
        patch_size: int = 80,
        semantic_role_count: int = 3,
        semantic_class_count: int = 10,
        patch_pooling_scale: int = 5,
        patch_resolution_m: float = 0.5,
        eligible_channel: int = 3,
        visible_channel: int = 4,
        hidden_dim: int = 64,
        token_dim: int = 32,
        patch_grid_size: int = 4,
        maximum_logit_step: float = 4.0,
    ) -> None:
        super().__init__()
        dimensions = {
            "score_dim": score_dim,
            "geometry_dim": geometry_dim,
            "visibility_dim": visibility_dim,
            "team_context_dim": team_context_dim,
            "patch_channels": patch_channels,
            "patch_size": patch_size,
            "semantic_role_count": semantic_role_count,
            "semantic_class_count": semantic_class_count,
            "patch_pooling_scale": patch_pooling_scale,
            "hidden_dim": hidden_dim,
            "token_dim": token_dim,
            "patch_grid_size": patch_grid_size,
        }
        if any(int(value) <= 0 for value in dimensions.values()):
            raise ValueError("all v41 head dimensions must be positive")
        if not math.isfinite(float(patch_resolution_m)) or float(
            patch_resolution_m
        ) <= 0.0:
            raise ValueError("patch resolution must be finite and positive")
        if not math.isfinite(float(maximum_logit_step)) or float(
            maximum_logit_step
        ) <= 0.0:
            raise ValueError("maximum logit step must be finite and positive")
        if not 0 <= int(eligible_channel) < int(patch_channels):
            raise ValueError("eligible patch channel is out of range")
        if not 0 <= int(visible_channel) < int(patch_channels):
            raise ValueError("visible patch channel is out of range")

        self.score_dim = int(score_dim)
        self.geometry_dim = int(geometry_dim)
        self.visibility_dim = int(visibility_dim)
        self.team_context_dim = int(team_context_dim)
        self.patch_channels = int(patch_channels)
        self.patch_size = int(patch_size)
        self.semantic_role_count = int(semantic_role_count)
        self.semantic_class_count = int(semantic_class_count)
        self.patch_pooling_scale = int(patch_pooling_scale)
        self.patch_resolution_m = float(patch_resolution_m)
        self.eligible_channel = int(eligible_channel)
        self.visible_channel = int(visible_channel)
        self.hidden_dim = int(hidden_dim)
        self.token_dim = int(token_dim)
        self.patch_grid_size = int(patch_grid_size)
        self.maximum_logit_step = float(maximum_logit_step)

        # Four explicit physical scalars are appended to the causal context:
        # log eligible area, base fraction, visible fraction, log base gain.
        context_width = (
            self.score_dim
            + self.geometry_dim
            + self.visibility_dim
            + self.team_context_dim
            + 4
        )
        patch_width = (
            self.patch_channels * self.patch_grid_size * self.patch_grid_size
        )
        semantic_width = self.semantic_role_count * self.semantic_class_count

        self.context_encoder = nn.Sequential(
            nn.LayerNorm(context_width),
            nn.Linear(context_width, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.patch_encoder = nn.Sequential(
            nn.LayerNorm(patch_width),
            nn.Linear(patch_width, self.hidden_dim),
            nn.GELU(),
        )
        self.semantic_encoder = nn.Sequential(
            nn.LayerNorm(semantic_width),
            nn.Linear(semantic_width, self.token_dim),
            nn.GELU(),
        )
        self.context_interaction = nn.Linear(
            self.hidden_dim, self.token_dim, bias=False
        )
        self.patch_interaction = nn.Linear(
            self.hidden_dim, self.token_dim, bias=False
        )
        fusion_width = (
            2 * self.hidden_dim + 3 * self.token_dim
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_width),
            nn.Linear(fusion_width, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def _unit_patch(self, patch: torch.Tensor) -> torch.Tensor:
        value = torch.as_tensor(patch)
        expected = (
            self.patch_channels,
            self.patch_size,
            self.patch_size,
        )
        if value.dim() < 3 or tuple(value.shape[-3:]) != expected:
            raise ValueError(
                "gain-path patch must end in "
                f"{expected}, got {tuple(value.shape)}"
            )
        if value.dtype == torch.uint8:
            value = value.to(dtype=torch.float32) / 255.0
        elif value.is_floating_point():
            value = value.to(dtype=torch.float32)
        else:
            raise TypeError("gain-path patch must be uint8 or floating point")
        if not bool(torch.isfinite(value).all()) or bool(
            ((value < 0.0) | (value > 1.0)).any()
        ):
            raise ValueError("gain-path patch must be finite in [0,1]")
        return value

    def physical_areas(
        self, patch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode native-cell-count fractions into square-metre areas."""

        value = self._unit_patch(patch)
        capacity = float(self.patch_pooling_scale**2)
        eligible_fraction = torch.round(
            value[..., self.eligible_channel, :, :] * capacity
        ) / capacity
        visible_fraction = torch.round(
            value[..., self.visible_channel, :, :] * capacity
        ) / capacity
        cell_area = self.patch_resolution_m**2
        return (
            eligible_fraction.sum(dim=(-2, -1)) * cell_area,
            visible_fraction.sum(dim=(-2, -1)) * cell_area,
        )

    @staticmethod
    def _check_pair_tensor(
        value: Any,
        *,
        pair_shape: Sequence[int],
        width: int,
        name: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        expected = tuple(int(v) for v in pair_shape) + (int(width),)
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must be finite")
        return tensor

    def forward(
        self,
        *,
        score_mid: torch.Tensor,
        geometry_features: torch.Tensor,
        visibility_features: torch.Tensor,
        patch_features: torch.Tensor,
        team_context_features: torch.Tensor,
        semantic_token: torch.Tensor,
        base_gain_m2: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> CandidateConditionedSemanticGainOutput:
        score = torch.as_tensor(score_mid)
        if score.dim() < 2 or int(score.shape[-1]) != self.score_dim:
            raise ValueError("score_mid has an invalid v41 shape")
        pair_shape = tuple(int(v) for v in score.shape[:-1])
        device, dtype = score.device, score.dtype
        if not dtype.is_floating_point:
            raise TypeError("score_mid must be floating point")
        geometry = self._check_pair_tensor(
            geometry_features,
            pair_shape=pair_shape,
            width=self.geometry_dim,
            name="geometry_features",
            device=device,
            dtype=dtype,
        )
        visibility = self._check_pair_tensor(
            visibility_features,
            pair_shape=pair_shape,
            width=self.visibility_dim,
            name="visibility_features",
            device=device,
            dtype=dtype,
        )
        team = self._check_pair_tensor(
            team_context_features,
            pair_shape=pair_shape,
            width=self.team_context_dim,
            name="team_context_features",
            device=device,
            dtype=dtype,
        )
        token = torch.as_tensor(semantic_token, device=device, dtype=dtype)
        expected_token = pair_shape + (
            self.semantic_role_count,
            self.semantic_class_count,
        )
        if tuple(token.shape) != expected_token:
            raise ValueError(f"semantic_token must have shape {expected_token}")
        if not bool(torch.isfinite(token).all()) or bool((token < 0.0).any()):
            raise ValueError("semantic_token must be finite and non-negative")

        patch = self._unit_patch(patch_features).to(device=device, dtype=dtype)
        expected_patch = pair_shape + (
            self.patch_channels,
            self.patch_size,
            self.patch_size,
        )
        if tuple(patch.shape) != expected_patch:
            raise ValueError(f"patch_features must have shape {expected_patch}")
        eligible_area, visible_area = self.physical_areas(patch)
        eligible_area = eligible_area.to(device=device, dtype=dtype)
        visible_area = visible_area.to(device=device, dtype=dtype)

        base = torch.as_tensor(base_gain_m2, device=device, dtype=dtype)
        if tuple(base.shape) != pair_shape or not bool(torch.isfinite(base).all()):
            raise ValueError("base_gain_m2 must be finite and match the pair shape")
        base = torch.minimum(base.clamp_min(0.0), eligible_area)
        nonempty = eligible_area > 0.0
        base_fraction = torch.where(
            nonempty,
            base / eligible_area.clamp_min(torch.finfo(dtype).tiny),
            torch.zeros_like(base),
        ).clamp(0.0, 1.0)
        visible_fraction = torch.where(
            nonempty,
            visible_area / eligible_area.clamp_min(torch.finfo(dtype).tiny),
            torch.zeros_like(base),
        ).clamp(0.0, 1.0)
        physical = torch.stack(
            (
                torch.log1p(eligible_area) / math.log1p(1600.0),
                base_fraction,
                visible_fraction,
                torch.log1p(base) / math.log1p(1600.0),
            ),
            dim=-1,
        )
        context = self.context_encoder(
            torch.cat((score, geometry, visibility, team, physical), dim=-1)
        )
        pooled_patch = F.adaptive_avg_pool2d(
            patch.reshape(-1, self.patch_channels, self.patch_size, self.patch_size),
            output_size=(self.patch_grid_size, self.patch_grid_size),
        ).reshape(*pair_shape, -1)
        patch_embedding = self.patch_encoder(pooled_patch)
        semantic_embedding = self.semantic_encoder(token.reshape(*pair_shape, -1))
        context_product = self.context_interaction(context) * semantic_embedding
        patch_product = self.patch_interaction(patch_embedding) * semantic_embedding
        raw = self.fusion(
            torch.cat(
                (
                    context,
                    patch_embedding,
                    semantic_embedding,
                    context_product,
                    patch_product,
                ),
                dim=-1,
            )
        ).squeeze(-1)
        residual = self.maximum_logit_step * torch.tanh(raw)

        epsilon = max(float(torch.finfo(dtype).eps), 1.0e-6)
        q0 = base_fraction.clamp(epsilon, 1.0 - epsilon)
        corrected_fraction = torch.sigmoid(torch.logit(q0) + residual)
        corrected = eligible_area * corrected_fraction
        corrected = torch.where(nonempty, corrected, torch.zeros_like(corrected))

        if valid_mask is not None:
            valid = torch.as_tensor(valid_mask, device=device, dtype=torch.bool)
            if tuple(valid.shape) != pair_shape:
                raise ValueError("valid_mask must match the pair shape")
            # Invalid cells stay on the frozen physical baseline.  They are
            # masked by assignment/loss, but this prevents arbitrary outputs
            # from leaking into diagnostics or row context.
            corrected = torch.where(valid, corrected, base)
            corrected_fraction = torch.where(
                valid, corrected_fraction, base_fraction
            )
            residual = torch.where(valid, residual, torch.zeros_like(residual))

        return CandidateConditionedSemanticGainOutput(
            coverage_gain_m2=corrected,
            eligible_area_m2=eligible_area,
            base_fraction=base_fraction,
            corrected_fraction=corrected_fraction,
            fraction_logit_residual=residual,
        )

    def contract(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            "architecture": (
                "candidate_conditioned_context_patch_semantic_interaction_"
                "bounded_fraction_logit_v41"
            ),
            "inputs": {
                "score_mid": self.score_dim,
                "explicit_geometry": self.geometry_dim,
                "explicit_visibility": self.visibility_dim,
                "gain_path_patch": [
                    self.patch_channels,
                    self.patch_size,
                    self.patch_size,
                ],
                "team_context": self.team_context_dim,
                "predicted_semantic_token": [
                    self.semantic_role_count,
                    self.semantic_class_count,
                ],
                "base_gain_m2": 1,
            },
            "forbidden_inputs": [
                "scene_id",
                "teacher_score",
                "teacher_assignment",
                "branch_after_state",
                "rollout_outcome_label",
                "privileged_component_id",
                "privileged_semantic_grid",
            ],
            "output": "coverage_gain_m2",
            "physical_bounds": "0<=gain<=decision_time_eligible_area_m2",
            "eligible_channel": self.eligible_channel,
            "visible_channel": self.visible_channel,
            "patch_pooling_scale": self.patch_pooling_scale,
            "patch_resolution_m": self.patch_resolution_m,
            "maximum_fraction_logit_step": self.maximum_logit_step,
            "parameter_count": sum(p.numel() for p in self.parameters()),
            "controls": list(CONTROL_NAMES),
        }


__all__ = [
    "CONTROL_NAMES",
    "SCHEMA",
    "CandidateConditionedSemanticGainHead",
    "CandidateConditionedSemanticGainOutput",
    "class_permuted_semantic_token",
    "same_mass_semantic_token",
    "semantic_token_for_control",
]
