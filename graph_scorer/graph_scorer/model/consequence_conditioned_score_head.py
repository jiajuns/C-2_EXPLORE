"""Final ScoreHead conditioned on four supervised physical consequences.

Unlike the historical rank reranker and the additive v1 fusion, this module
does not assign a fixed signed weight to each prediction.  The four detached
physical predictions are part of the learned pair-level ScoreHead input.  The
same network is re-evaluated with one consequence feature neutralized to
produce exact, same-checkpoint leave-one-head-out counterfactual scores.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .consequence_score_fusion import (
    CONSEQUENCE_NAMES,
    CONSEQUENCE_SIGNS,
    CONSEQUENCE_TRANSFORMS,
    DEFAULT_CONSEQUENCE_SCALES,
    RESOURCE_DIM,
)


AUDIT_SCHEMA = "consequence_conditioned_score_head.v1"
TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE = (
    "deconfounded_global_calibration_v11"
)
TARGETED_GLOBAL_CALIBRATION_NAMES = (
    "travel_cost",
    "communication_risk",
)
STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE = (
    "deconfounded_stable_leverage_calibration_v12"
)
STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE = (
    "deconfounded_stable_leverage_mlp_v13"
)
ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE = (
    "deconfounded_assignment_boundary_mlp_v14"
)
MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE = (
    "deconfounded_masked_assignment_boundary_mlp_v15"
)
INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE = (
    "deconfounded_masked_independent_monotonic_v16"
)
INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE = (
    "deconfounded_masked_independent_boundary_linear_v17"
)
CENTERED_BOUNDARY_LINEAR_ARCHITECTURE = (
    "deconfounded_masked_independent_centered_boundary_linear_v18"
)
STABLE_LEVERAGE_CALIBRATION_ARCHITECTURES = (
    STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
    STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
)

CALIBRATION_SCALE_GRID = (
    0.05,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
)


def consequence_conditioned_score_head_kwargs(
    model_config: Mapping[str, Any],
    *,
    context_dim: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve the canonical ScoreHead constructor contract from config.

    Runtime construction and offline checkpoint selection must share this
    resolver.  A second handwritten argument list previously omitted
    non-default normalization and boundary-gate settings.
    """

    model_cfg = dict(model_config)
    resolved_context_dim = int(
        model_cfg.get("d_score_mid", 128)
        if context_dim is None
        else context_dim
    )
    return {
        "context_dim": resolved_context_dim,
        "hidden_dim": int(
            model_cfg.get("consequence_conditioned_score_head_hidden", 192)
        ),
        "scales": model_cfg.get("consequence_conditioned_score_head_scales"),
        "detach_consequences": bool(
            model_cfg.get(
                "consequence_conditioned_score_head_detach_consequences",
                True,
            )
        ),
        "residual_bound": float(
            model_cfg.get(
                "consequence_conditioned_score_head_residual_bound", 2.0
            )
        ),
        "architecture": str(
            model_cfg.get(
                "consequence_conditioned_score_head_architecture",
                "monotonic_context_v1",
            )
        ),
        "initial_sensitivities": model_cfg.get(
            "consequence_conditioned_score_head_initial_sensitivities"
        ),
        "teacher_aligned_normalization": bool(
            model_cfg.get(
                "consequence_conditioned_score_head_teacher_aligned_normalization",
                False,
            )
        ),
        "boundary_maximum_global_multiplier": float(
            model_cfg.get(
                "consequence_conditioned_score_head_boundary_maximum_global_multiplier",
                1.25,
            )
        ),
        "boundary_maximum_row_multiplier": float(
            model_cfg.get(
                "consequence_conditioned_score_head_boundary_maximum_row_multiplier",
                1.25,
            )
        ),
        "boundary_decision_common_mode_heads": tuple(
            str(name)
            for name in model_cfg.get(
                "consequence_conditioned_score_head_decision_common_mode_heads",
                (),
            )
        ),
        "boundary_decision_common_mode_minimum_multiplier": float(
            model_cfg.get(
                "consequence_conditioned_score_head_decision_common_mode_minimum_multiplier",
                1.0,
            )
        ),
        "boundary_decision_common_mode_multiplier_grid": tuple(
            float(value)
            for value in model_cfg.get(
                "consequence_conditioned_score_head_decision_common_mode_multiplier_grid",
                (),
            )
        ),
        "boundary_decision_common_mode_full_evidence": bool(
            model_cfg.get(
                "consequence_conditioned_score_head_decision_common_mode_full_evidence",
                False,
            )
        ),
    }


class NeutralBaseResidualAdapter(nn.Module):
    """Zero-initialized residual that removes outcomes from the frozen base.

    The adapter sees only the frozen decision-time score representation.  It is
    supervised toward ``teacher_score - sum(true consequence contributions)``;
    consequence predictions are then added exactly once by the conditioned
    ScoreHead.
    """

    def __init__(self, context_dim: int) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        if self.context_dim <= 0:
            raise ValueError("neutral base context width must be positive")
        self.projection = nn.Linear(self.context_dim, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.dim() != 3 or int(context.size(-1)) != self.context_dim:
            raise ValueError(
                "neutral base context must be [N,M,context_dim]"
            )
        # The v19 optimizer owns only this low-capacity output adapter.  The
        # explicit detach prevents accidental future config drift from changing
        # the physical/shared representation.
        return self.projection(context.detach()).squeeze(-1)

    def contract(self) -> Dict[str, Any]:
        return {
            "schema": "four_consequence_neutral_base_adapter.v19",
            "target": "teacher_score_minus_exact_four_label_contributions",
            "identity_initialized": True,
            "parent_score_head_modified": False,
            "context_detached": True,
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
        }


class PositiveGlobalConsequenceCalibration(nn.Module):
    """Bounded positive Travel/Comm scales for a frozen v6 ScoreHead."""

    def __init__(self, *, minimum: float = 0.05, maximum: float = 20.0) -> None:
        super().__init__()
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        if (
            not math.isfinite(self.minimum)
            or not math.isfinite(self.maximum)
            or self.minimum <= 0.0
            or self.maximum <= self.minimum
            or not self.minimum < 1.0 < self.maximum
        ):
            raise ValueError(
                "global calibration bounds must be finite, positive, and "
                "contain one"
            )
        self.log_scales = nn.ParameterDict(
            {
                name: nn.Parameter(torch.zeros((), dtype=torch.float32))
                for name in TARGETED_GLOBAL_CALIBRATION_NAMES
            }
        )

    def forward(self) -> Dict[str, torch.Tensor]:
        lower = math.log(self.minimum)
        upper = math.log(self.maximum)
        return {
            name: torch.exp(self.log_scales[name].clamp(lower, upper))
            for name in TARGETED_GLOBAL_CALIBRATION_NAMES
        }

    def contract(self) -> Dict[str, Any]:
        scales = self()
        return {
            "enabled": True,
            "heads": list(TARGETED_GLOBAL_CALIBRATION_NAMES),
            "parameterization": "exp(clamp(log_scale))",
            "minimum_scale": self.minimum,
            "maximum_scale": self.maximum,
            "initial_scale": 1.0,
            "current_scales": {
                name: float(value.detach().cpu())
                for name, value in scales.items()
            },
        }


class StableLeverageConsequenceCalibration(nn.Module):
    """Low-capacity row scales from invariant decision-boundary evidence.

    No learned ScoreHead context enters this module.  Each head sees robot
    resources, bounded base-score statistics, its own consequence statistics,
    and its alignment with the current base-score ranking.  A pooled copy of
    the same evidence represents cross-robot assignment competition without
    exposing scene identity or high-dimensional embeddings.
    """

    LOCAL_EVIDENCE_DIM = RESOURCE_DIM + 3 + 4 + 6
    INPUT_DIM = 2 * LOCAL_EVIDENCE_DIM

    def __init__(
        self,
        *,
        minimum: float = 0.05,
        maximum: float = 4.0,
        hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.hidden_dim = int(hidden_dim)
        if (
            not math.isfinite(self.minimum)
            or not math.isfinite(self.maximum)
            or self.minimum <= 0.0
            or self.maximum <= self.minimum
            or not self.minimum < 1.0 < self.maximum
        ):
            raise ValueError(
                "stable leverage bounds must be finite, positive, and "
                "contain one"
            )
        if self.hidden_dim < 0:
            raise ValueError("stable leverage hidden_dim must be non-negative")
        self.log_scale_gates = nn.ModuleDict()
        for name in TARGETED_GLOBAL_CALIBRATION_NAMES:
            self.log_scale_gates[name] = (
                nn.Linear(self.INPUT_DIM, 1)
                if self.hidden_dim == 0
                else nn.Sequential(
                    nn.Linear(self.INPUT_DIM, self.hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim, 1),
                )
            )
        for gate in self.log_scale_gates.values():
            output = gate if isinstance(gate, nn.Linear) else gate[-1]
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    @staticmethod
    def _gather_row(value: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return value.gather(1, index.unsqueeze(1)).squeeze(1)

    def _local_evidence(
        self,
        base_score: torch.Tensor,
        robot_resources: torch.Tensor,
        signed_feature: torch.Tensor,
    ) -> torch.Tensor:
        base = base_score.detach()
        feature = signed_feature.detach()
        resources = torch.tanh(
            robot_resources.to(device=base.device, dtype=base.dtype).detach()
        )
        base_minimum = base.amin(dim=1)
        base_maximum = base.amax(dim=1)
        base_range = base_maximum - base_minimum
        base_statistics = torch.stack(
            (
                torch.tanh(base.mean(dim=1)),
                torch.tanh(base.std(dim=1, unbiased=False)),
                torch.tanh(base_range),
            ),
            dim=-1,
        )
        magnitude = feature.abs()
        feature_statistics = torch.stack(
            (
                magnitude.mean(dim=1),
                magnitude.std(dim=1, unbiased=False),
                magnitude.amax(dim=1) - magnitude.amin(dim=1),
                magnitude.amax(dim=1),
            ),
            dim=-1,
        )
        centered_base = base - base.mean(dim=1, keepdim=True)
        centered_feature = feature - feature.mean(dim=1, keepdim=True)
        covariance = (centered_base * centered_feature).mean(dim=1)
        denominator = (
            centered_base.square().mean(dim=1)
            * centered_feature.square().mean(dim=1)
        ).sqrt().clamp_min(1.0e-6)
        correlation = (covariance / denominator).clamp(-1.0, 1.0)

        base_top_index = base.argmax(dim=1)
        feature_best_index = feature.argmax(dim=1)
        feature_at_base_top = self._gather_row(feature, base_top_index)
        feature_best = self._gather_row(feature, feature_best_index)
        base_at_feature_best = self._gather_row(base, feature_best_index)
        base_gap = (
            base_maximum - base_at_feature_best
        ).clamp_min(0.0)
        normalized_base_gap = (
            base_gap / base_range.clamp_min(1.0e-6)
        ).clamp(0.0, 1.0)
        cross_statistics = torch.stack(
            (
                correlation,
                feature_at_base_top,
                feature_best,
                (feature_best - feature_at_base_top).clamp(0.0, 2.0),
                normalized_base_gap,
                (base_top_index != feature_best_index).to(base.dtype),
            ),
            dim=-1,
        )
        return torch.cat(
            (
                resources,
                base_statistics,
                feature_statistics,
                cross_statistics,
            ),
            dim=-1,
        )

    def forward(
        self,
        base_score: torch.Tensor,
        robot_resources: torch.Tensor,
        consequence_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        lower = math.log(self.minimum)
        upper = math.log(self.maximum)
        scales: Dict[str, torch.Tensor] = {}
        for name in TARGETED_GLOBAL_CALIBRATION_NAMES:
            index = CONSEQUENCE_NAMES.index(name)
            local = self._local_evidence(
                base_score,
                robot_resources,
                consequence_features[..., index],
            )
            pooled = local.mean(dim=0, keepdim=True).expand_as(local)
            gate_input = torch.cat((local, pooled), dim=-1)
            raw = self.log_scale_gates[name](gate_input).squeeze(-1)
            scales[name] = torch.exp(raw.clamp(lower, upper))
        return scales

    def contract(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "heads": list(TARGETED_GLOBAL_CALIBRATION_NAMES),
            "parameterization": (
                "exp(clamp(linear(stable_evidence)))"
                if self.hidden_dim == 0
                else "exp(clamp(mlp(stable_evidence)))"
            ),
            "minimum_scale": self.minimum,
            "maximum_scale": self.maximum,
            "initial_scale": 1.0,
            "input_dim": self.INPUT_DIM,
            "hidden_dim": self.hidden_dim,
            "calibrator_type": (
                "linear" if self.hidden_dim == 0 else "one_hidden_layer_mlp"
            ),
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "uses_high_dimensional_score_context": False,
            "evidence": [
                "robot_resources",
                "base_score_bounded_statistics",
                "own_consequence_bounded_statistics",
                "base_consequence_rank_correlation",
                "base_top_vs_consequence_best_gap",
                "cross_robot_pooled_stable_evidence",
            ],
        }


class AssignmentBoundaryConsequenceCalibration(nn.Module):
    """Predict Travel/Comm leverage from candidate-level decision margins.

    The earlier stable calibrator compressed every candidate row into a few
    moments.  That representation cannot distinguish the discrete score
    boundaries at which Hungarian changes an assignment.  This calibrator
    instead observes the frozen parent ScoreHead's exact no-head score and
    exact unit leave-one-out effect at the same scale grid used by the training
    oracle.  It also includes cross-robot column pressure.  All evidence is
    detached, permutation-invariant over candidate ordering, and contains no
    learned context or scene identity.
    """

    # resources + no-head moments + unit-effect moments + five grid features
    # for each of the nine preregistered positive scales.
    INPUT_DIM = RESOURCE_DIM + 3 + 4 + 5 * len(CALIBRATION_SCALE_GRID)

    def __init__(
        self,
        *,
        minimum: float = 0.05,
        maximum: float = 4.0,
        hidden_dim: int = 16,
        mask_aware: bool = False,
    ) -> None:
        super().__init__()
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.hidden_dim = int(hidden_dim)
        self.mask_aware = bool(mask_aware)
        if (
            not math.isfinite(self.minimum)
            or not math.isfinite(self.maximum)
            or self.minimum <= 0.0
            or self.maximum <= self.minimum
            or not self.minimum < 1.0 < self.maximum
        ):
            raise ValueError(
                "assignment-boundary bounds must be finite, positive, and "
                "contain one"
            )
        if self.hidden_dim <= 0:
            raise ValueError(
                "assignment-boundary hidden_dim must be positive"
            )
        self.log_scale_gates = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(self.INPUT_DIM, self.hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim, 1),
                )
                for name in TARGETED_GLOBAL_CALIBRATION_NAMES
            }
        )
        for gate in self.log_scale_gates.values():
            nn.init.zeros_(gate[-1].weight)
            nn.init.zeros_(gate[-1].bias)

    @staticmethod
    def _gather_row(value: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return value.gather(1, index.unsqueeze(1)).squeeze(1)

    @staticmethod
    def _resolved_mask(
        value: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if valid_mask is None:
            return torch.ones_like(value, dtype=torch.bool)
        mask = torch.as_tensor(
            valid_mask,
            device=value.device,
            dtype=torch.bool,
        )
        if tuple(mask.shape) != tuple(value.shape):
            raise ValueError(
                "assignment-boundary valid_mask must match score shape"
            )
        return mask

    @staticmethod
    def _masked_statistics(
        value: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        mask = valid_mask.to(device=value.device, dtype=torch.bool)
        count = mask.sum(dim=1).clamp_min(1).to(dtype=value.dtype)
        masked = torch.where(mask, value, torch.zeros_like(value))
        mean = masked.sum(dim=1) / count
        centered = torch.where(
            mask,
            value - mean.unsqueeze(1),
            torch.zeros_like(value),
        )
        std = (centered.square().sum(dim=1) / count).sqrt()
        minimum = torch.where(
            mask, value, torch.full_like(value, torch.inf)
        ).amin(dim=1)
        maximum = torch.where(
            mask, value, torch.full_like(value, -torch.inf)
        ).amax(dim=1)
        has_valid = mask.any(dim=1)
        minimum = torch.where(has_valid, minimum, torch.zeros_like(minimum))
        maximum = torch.where(has_valid, maximum, torch.zeros_like(maximum))
        return mean, std, minimum, maximum, has_valid

    @classmethod
    def _top_margin(
        cls,
        value: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if int(value.shape[1]) <= 0:
            raise ValueError(
                "assignment-boundary calibration requires candidates"
            )
        mask = cls._resolved_mask(value, valid_mask)
        masked = value.masked_fill(~mask, -torch.inf)
        valid_count = mask.sum(dim=1)
        top_count = min(2, int(value.shape[1]))
        top = torch.topk(masked, k=top_count, dim=1)
        top_index = top.indices[:, 0]
        if top_count == 1:
            margin = value.new_zeros(value.shape[0])
        else:
            margin = top.values[:, 0] - top.values[:, 1]
        margin = torch.where(
            valid_count >= 2,
            margin,
            torch.zeros_like(margin),
        )
        top_index = torch.where(
            valid_count >= 1,
            top_index,
            torch.zeros_like(top_index),
        )
        return margin, top_index

    @classmethod
    def _other_robot_pressure(
        cls,
        parent_score: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_rows = int(parent_score.shape[0])
        if num_rows <= 1:
            mask = cls._resolved_mask(parent_score, valid_mask)
            _, _, minimum, maximum, _ = cls._masked_statistics(
                parent_score, mask
            )
            floor = minimum - (maximum - minimum).clamp_min(1.0)
            return floor.unsqueeze(1).expand_as(parent_score)
        mask = cls._resolved_mask(parent_score, valid_mask)
        expanded = parent_score.unsqueeze(0).expand(num_rows, -1, -1)
        expanded_mask = mask.unsqueeze(0).expand(num_rows, -1, -1)
        same_row = torch.eye(
            num_rows,
            device=parent_score.device,
            dtype=torch.bool,
        ).unsqueeze(-1)
        competitor_mask = expanded_mask & ~same_row
        pressure = expanded.masked_fill(
            ~competitor_mask, -torch.inf
        ).amax(dim=1)
        has_competitor = competitor_mask.any(dim=1)
        _, _, minimum, maximum, _ = cls._masked_statistics(
            parent_score, mask
        )
        floor = minimum - (maximum - minimum).clamp_min(1.0)
        return torch.where(
            has_competitor,
            pressure,
            floor.unsqueeze(1).expand_as(parent_score),
        )

    def _boundary_evidence(
        self,
        parent_score: torch.Tensor,
        score_without_head: torch.Tensor,
        unit_effect: torch.Tensor,
        robot_resources: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        dynamic_column_pressure: bool = False,
    ) -> torch.Tensor:
        parent = parent_score.detach()
        without = score_without_head.detach()
        effect = unit_effect.detach()
        resources = torch.tanh(
            robot_resources.to(
                device=parent.device, dtype=parent.dtype
            ).detach()
        )
        expected = tuple(parent.shape)
        if tuple(without.shape) != expected or tuple(effect.shape) != expected:
            raise ValueError(
                "assignment-boundary score/effect shapes must match parent"
            )
        if tuple(resources.shape) != (parent.shape[0], RESOURCE_DIM):
            raise ValueError(
                "assignment-boundary resources must have shape [N,5]"
            )
        mask = self._resolved_mask(parent, valid_mask)
        (
            without_mean,
            without_std,
            without_minimum,
            without_maximum,
            row_has_valid,
        ) = self._masked_statistics(without, mask)
        (
            effect_mean,
            effect_std,
            effect_minimum,
            effect_maximum,
            _,
        ) = self._masked_statistics(effect, mask)
        without_range = (without_maximum - without_minimum).clamp_min(1.0e-6)
        effect_range = (effect_maximum - effect_minimum).clamp_min(1.0e-6)
        effect_abs_maximum = torch.where(
            mask,
            effect.abs(),
            torch.zeros_like(effect),
        ).amax(dim=1)
        moments = torch.stack(
            (
                torch.tanh(without_mean),
                torch.tanh(without_std),
                torch.tanh(without_range),
                torch.tanh(effect_mean),
                torch.tanh(effect_std),
                torch.tanh(effect_range),
                torch.tanh(effect_abs_maximum),
            ),
            dim=-1,
        )

        # Historical v14/v15 checkpoints used the unit-scale parent pressure
        # for every point in the scale grid.  Keep that path unchanged by
        # default.  The independent v17 calibrator opts into recomputing the
        # competing robots' column scores at every candidate scale: otherwise
        # its "boundary" evidence describes a score matrix that can never be
        # presented to Hungarian when a head moves away from its nominal scale.
        fixed_pressure = (
            None
            if dynamic_column_pressure
            else self._other_robot_pressure(parent, mask)
        )
        effect_center = effect_mean
        grid_features = []
        for scale in CALIBRATION_SCALE_GRID:
            candidate = without + float(scale) * effect
            pressure = (
                self._other_robot_pressure(candidate, mask)
                if dynamic_column_pressure
                else fixed_pressure
            )
            assert pressure is not None
            row_margin, row_top = self._top_margin(candidate, mask)
            contention = candidate - pressure
            contention_margin, contention_top = self._top_margin(
                contention, mask
            )
            _, _, candidate_minimum, candidate_maximum, _ = (
                self._masked_statistics(candidate, mask)
            )
            _, _, contention_minimum, contention_maximum, _ = (
                self._masked_statistics(contention, mask)
            )
            candidate_range = (
                candidate_maximum - candidate_minimum
            ).clamp_min(1.0e-6)
            contention_range = (
                contention_maximum - contention_minimum
            ).clamp_min(1.0e-6)
            row_effect = (
                self._gather_row(effect, row_top) - effect_center
            ) / effect_range
            contention_effect = (
                self._gather_row(effect, contention_top) - effect_center
            ) / effect_range
            grid_features.extend(
                (
                    (row_margin / candidate_range).clamp(0.0, 1.0),
                    (
                        contention_margin / contention_range
                    ).clamp(0.0, 1.0),
                    torch.tanh(row_effect),
                    torch.tanh(contention_effect),
                    (
                        (row_top == contention_top) & row_has_valid
                    ).to(parent.dtype),
                )
            )
        evidence = torch.cat(
            (resources, moments, torch.stack(grid_features, dim=-1)),
            dim=-1,
        )
        if tuple(evidence.shape) != (parent.shape[0], self.INPUT_DIM):
            raise RuntimeError(
                "assignment-boundary evidence dimension drifted"
            )
        return evidence

    def forward(
        self,
        parent_score: torch.Tensor,
        robot_resources: torch.Tensor,
        score_without_head: Mapping[str, torch.Tensor],
        unit_effect: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        lower = math.log(self.minimum)
        upper = math.log(self.maximum)
        scales: Dict[str, torch.Tensor] = {}
        for name in TARGETED_GLOBAL_CALIBRATION_NAMES:
            if name not in score_without_head or name not in unit_effect:
                raise ValueError(
                    f"assignment-boundary evidence missing {name!r}"
                )
            evidence = self._boundary_evidence(
                parent_score,
                score_without_head[name],
                unit_effect[name],
                robot_resources,
                valid_mask if self.mask_aware else None,
            )
            raw = self.log_scale_gates[name](evidence).squeeze(-1)
            scales[name] = torch.exp(raw.clamp(lower, upper))
        return scales

    def contract(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "heads": list(TARGETED_GLOBAL_CALIBRATION_NAMES),
            "parameterization": "exp(clamp(mlp(assignment_boundary_evidence)))",
            "minimum_scale": self.minimum,
            "maximum_scale": self.maximum,
            "initial_scale": 1.0,
            "input_dim": self.INPUT_DIM,
            "hidden_dim": self.hidden_dim,
            "calibrator_type": "one_hidden_layer_assignment_boundary_mlp",
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "uses_high_dimensional_score_context": False,
            "uses_scene_identity": False,
            "decision_valid_mask_required": self.mask_aware,
            "invalid_candidates_excluded_from_evidence": self.mask_aware,
            "exact_linear_row_scale_effect": True,
            "scale_grid": list(CALIBRATION_SCALE_GRID),
            "evidence": [
                "robot_resources",
                "exact_parent_score_without_head",
                "exact_parent_unit_leave_one_out_effect",
                "candidate_margin_at_each_scale",
                "cross_robot_column_pressure_at_each_scale",
            ],
        }


class IndependentBoundaryConsequenceCalibration(
    AssignmentBoundaryConsequenceCalibration
):
    """Four independent linear gates over masked assignment evidence.

    This deliberately reuses the audited v15 boundary evidence but removes
    its hidden layer and extends it to all four consequences.  Outputs are
    positive per-robot scales around the physical teacher sensitivities.
    Boundary evidence sweeps *multipliers of the nominal contribution* rather
    than one shared absolute grid: a multiplier of one means 1.0 for Gain,
    0.25 for Travel, 3.0 for Comm, and 8.0 for Switch under the default
    contract.  Candidate ordering inside a physical head is therefore
    preserved while each robot row can attenuate redundant or unreliable
    evidence near a different Hungarian boundary.
    """

    def __init__(
        self,
        initial_scales: Mapping[str, float],
        *,
        minimum: float = 0.05,
        maximum: float = 20.0,
    ) -> None:
        nn.Module.__init__(self)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.hidden_dim = 0
        self.mask_aware = True
        if (
            not math.isfinite(self.minimum)
            or not math.isfinite(self.maximum)
            or self.minimum <= 0.0
            or self.maximum <= self.minimum
        ):
            raise ValueError(
                "independent boundary bounds must be finite and positive"
            )
        resolved = {name: float(initial_scales[name]) for name in CONSEQUENCE_NAMES}
        if set(initial_scales) != set(CONSEQUENCE_NAMES) or any(
            not math.isfinite(value)
            or not self.minimum <= value <= self.maximum
            for value in resolved.values()
        ):
            raise ValueError(
                "independent boundary initial scales must cover all heads "
                "inside the declared bounds"
            )
        self.initial_scales = resolved
        self.log_scale_gates = nn.ModuleDict(
            {
                name: nn.Linear(self.INPUT_DIM, 1)
                for name in CONSEQUENCE_NAMES
            }
        )
        for name, gate in self.log_scale_gates.items():
            nn.init.zeros_(gate.weight)
            # The gate predicts a log multiplier around the declared nominal
            # scale.  Zero initialization is an exact multiplier of one.
            nn.init.zeros_(gate.bias)

    def forward(
        self,
        nominal_parent_score: torch.Tensor,
        robot_resources: torch.Tensor,
        nominal_score_without_head: Mapping[str, torch.Tensor],
        nominal_effect: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        lower = math.log(self.minimum)
        upper = math.log(self.maximum)
        scales: Dict[str, torch.Tensor] = {}
        for name in CONSEQUENCE_NAMES:
            if (
                name not in nominal_score_without_head
                or name not in nominal_effect
            ):
                raise ValueError(
                    f"independent boundary evidence missing {name!r}"
                )
            evidence = self._boundary_evidence(
                nominal_parent_score,
                nominal_score_without_head[name],
                nominal_effect[name],
                robot_resources,
                valid_mask,
                dynamic_column_pressure=True,
            )
            raw = self.log_scale_gates[name](evidence).squeeze(-1)
            absolute_log_scale = raw + math.log(self.initial_scales[name])
            scales[name] = torch.exp(absolute_log_scale.clamp(lower, upper))
        return scales

    def contract(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "heads": list(CONSEQUENCE_NAMES),
            "parameterization": (
                "exp(clamp(log(nominal_scale)+linear("
                "masked_assignment_boundary_evidence)))"
            ),
            "minimum_scale": self.minimum,
            "maximum_scale": self.maximum,
            "initial_scales": dict(self.initial_scales),
            "input_dim": self.INPUT_DIM,
            "calibrator_type": "per_head_linear_assignment_boundary",
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "uses_high_dimensional_score_context": False,
            "uses_scene_identity": False,
            "candidate_invariant_within_robot_head": True,
            "scale_grid_semantics": "multiplier_of_nominal_contribution",
            "column_pressure_recomputed_at_each_grid_multiplier": True,
            "scale_grid": list(CALIBRATION_SCALE_GRID),
            "exact_linear_row_scale_effect": True,
            "decision_valid_mask_required": True,
            "invalid_candidates_excluded_from_evidence": True,
            "evidence": [
                "robot_resources",
                "nominal_score_without_head",
                "nominal_consequence_effect",
                "candidate_margin_at_nominal_multiplier_grid",
                "dynamic_cross_robot_column_pressure_at_multiplier_grid",
            ],
        }


class CenteredBoundaryConsequenceCalibration(
    IndependentBoundaryConsequenceCalibration
):
    """Separate bounded global scales from zero-mean row adaptation.

    v17 allowed every boundary feature (and the linear bias) to move the
    population-wide scale.  On the small calibration split this collapsed
    Travel/Comm globally instead of learning when a particular robot row was
    unreliable.  v18 gives each head one explicit global log offset and a
    bias-free boundary gate whose log residual is centered across valid robot
    rows in the same decision.  Both components are bounded around the
    preregistered physical scale.  An optional low-capacity decision-level
    safety gate can attenuate selected heads jointly across all robot rows when
    pooled assignment evidence indicates that the consequence is unreliable.
    """

    _NOMINAL_GRID_OFFSET = 5 * CALIBRATION_SCALE_GRID.index(1.0)
    COMMON_MODE_EVIDENCE_INDICES = (
        RESOURCE_DIM + 1,  # no-head score spread
        RESOURCE_DIM + 4,  # consequence-effect spread
        RESOURCE_DIM + 6,  # maximum absolute consequence effect
        RESOURCE_DIM + 7 + _NOMINAL_GRID_OFFSET + 1,  # column-contention margin
        RESOURCE_DIM + 7 + _NOMINAL_GRID_OFFSET + 4,  # row/column top agreement
    )
    COMMON_MODE_INPUT_DIM = len(COMMON_MODE_EVIDENCE_INDICES)

    def __init__(
        self,
        initial_scales: Mapping[str, float],
        *,
        minimum: float = 0.05,
        maximum: float = 20.0,
        maximum_global_multiplier: float = 1.25,
        maximum_row_multiplier: float = 1.25,
        decision_common_mode_heads: Sequence[str] = (),
        decision_common_mode_minimum_multiplier: float = 1.0,
        decision_common_mode_multiplier_grid: Sequence[float] = (),
        decision_common_mode_full_evidence: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.hidden_dim = 0
        self.mask_aware = True
        self.maximum_global_multiplier = float(maximum_global_multiplier)
        self.maximum_row_multiplier = float(maximum_row_multiplier)
        self.decision_common_mode_heads = tuple(
            dict.fromkeys(str(name) for name in decision_common_mode_heads)
        )
        self.decision_common_mode_minimum_multiplier = float(
            decision_common_mode_minimum_multiplier
        )
        self.decision_common_mode_multiplier_grid = tuple(
            float(value) for value in decision_common_mode_multiplier_grid
        )
        self.decision_common_mode_full_evidence = bool(
            decision_common_mode_full_evidence
        )
        if (
            not math.isfinite(self.minimum)
            or not math.isfinite(self.maximum)
            or self.minimum <= 0.0
            or self.maximum <= self.minimum
            or not math.isfinite(self.maximum_global_multiplier)
            or not math.isfinite(self.maximum_row_multiplier)
            or self.maximum_global_multiplier <= 1.0
            or self.maximum_row_multiplier <= 1.0
        ):
            raise ValueError(
                "centered boundary bounds/multipliers must be finite and valid"
            )
        unknown_common_mode = sorted(
            set(self.decision_common_mode_heads) - set(CONSEQUENCE_NAMES)
        )
        if unknown_common_mode:
            raise ValueError(
                "decision common-mode heads are unsupported: "
                + ", ".join(unknown_common_mode)
            )
        if self.decision_common_mode_heads:
            if (
                not math.isfinite(
                    self.decision_common_mode_minimum_multiplier
                )
                or not 0.0
                <= self.decision_common_mode_minimum_multiplier
                < 1.0
            ):
                raise ValueError(
                    "enabled decision common-mode gate requires a minimum "
                    "multiplier in [0, 1)"
                )
        if self.decision_common_mode_multiplier_grid:
            grid = self.decision_common_mode_multiplier_grid
            if (
                not self.decision_common_mode_heads
                or tuple(sorted(set(grid))) != grid
                or grid[0] != 0.0
                or grid[-1] != 1.0
                or any(
                    not math.isfinite(value) or not 0.0 <= value <= 1.0
                    for value in grid
                )
            ):
                raise ValueError(
                    "quantized decision common-mode grid must be sorted, "
                    "unique, span [0,1], and have at least one enabled head"
                )
            if self.decision_common_mode_minimum_multiplier != 0.0:
                raise ValueError(
                    "quantized decision common-mode requires exact zero bypass"
                )
            if not self.decision_common_mode_full_evidence:
                raise ValueError(
                    "quantized decision common-mode requires full pooled evidence"
                )
        resolved = {
            name: float(initial_scales[name]) for name in CONSEQUENCE_NAMES
        }
        if set(initial_scales) != set(CONSEQUENCE_NAMES) or any(
            not math.isfinite(value)
            or not self.minimum <= value <= self.maximum
            for value in resolved.values()
        ):
            raise ValueError(
                "centered boundary initial scales must cover all heads "
                "inside the declared bounds"
            )
        self.initial_scales = resolved
        self.global_log_scale_offsets = nn.ParameterDict(
            {
                name: nn.Parameter(torch.zeros((), dtype=torch.float32))
                for name in CONSEQUENCE_NAMES
            }
        )
        self.log_scale_gates = nn.ModuleDict(
            {
                name: nn.Linear(self.INPUT_DIM, 1, bias=False)
                for name in CONSEQUENCE_NAMES
            }
        )
        for gate in self.log_scale_gates.values():
            nn.init.zeros_(gate.weight)
        common_input_dim = (
            2 * self.INPUT_DIM
            if self.decision_common_mode_full_evidence
            else self.COMMON_MODE_INPUT_DIM
        )
        common_output_dim = (
            len(self.decision_common_mode_multiplier_grid)
            if self.decision_common_mode_multiplier_grid
            else 1
        )
        self.decision_common_mode_gates = nn.ModuleDict(
            {
                name: nn.Linear(
                    common_input_dim,
                    common_output_dim,
                    bias=False,
                )
                for name in self.decision_common_mode_heads
            }
        )
        for gate in self.decision_common_mode_gates.values():
            nn.init.zeros_(gate.weight)

    @staticmethod
    def _bounded_log_residual(
        raw: torch.Tensor,
        maximum_multiplier: float,
    ) -> torch.Tensor:
        bound = math.log(float(maximum_multiplier))
        return bound * torch.tanh(raw / bound)

    @classmethod
    def _pooled_decision_common_mode_evidence(
        cls,
        row_evidence: torch.Tensor,
        valid_rows: torch.Tensor,
    ) -> torch.Tensor:
        if row_evidence.dim() != 2 or int(row_evidence.shape[1]) != cls.INPUT_DIM:
            raise ValueError(
                "decision common-mode row evidence must have shape [N,input_dim]"
            )
        rows = torch.as_tensor(
            valid_rows,
            device=row_evidence.device,
            dtype=torch.bool,
        ).reshape(-1)
        if int(rows.numel()) != int(row_evidence.shape[0]):
            raise ValueError(
                "decision common-mode valid rows must align with row evidence"
            )
        indices = torch.tensor(
            cls.COMMON_MODE_EVIDENCE_INDICES,
            device=row_evidence.device,
            dtype=torch.long,
        )
        selected = row_evidence.index_select(1, indices)
        if bool(rows.any()):
            return selected[rows].mean(dim=0)
        return selected.new_zeros((cls.COMMON_MODE_INPUT_DIM,))

    def _decision_common_mode_multiplier(
        self,
        name: str,
        row_evidence: torch.Tensor,
        valid_rows: torch.Tensor,
    ) -> torch.Tensor:
        return self._decision_common_mode_output(
            name,
            row_evidence,
            valid_rows,
        )["multiplier"]

    @classmethod
    def _pooled_full_decision_common_mode_evidence(
        cls,
        row_evidence: torch.Tensor,
        valid_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Pool all boundary evidence without robot-order dependence.

        The old five-value mean could identify contribution magnitude but not
        whether a Coverage ordering was trustworthy.  Mean and population
        standard deviation over the complete masked boundary grid retain
        confidence and boundary-shape information while remaining invariant
        to robot and candidate order without adding high-capacity context.
        """

        if row_evidence.dim() != 2 or int(row_evidence.shape[1]) != cls.INPUT_DIM:
            raise ValueError(
                "full decision common-mode evidence must be [N,input_dim]"
            )
        rows = torch.as_tensor(
            valid_rows,
            device=row_evidence.device,
            dtype=torch.bool,
        ).reshape(-1)
        if int(rows.numel()) != int(row_evidence.shape[0]):
            raise ValueError(
                "full decision common-mode valid rows must align with evidence"
            )
        if not bool(rows.any()):
            return row_evidence.new_zeros((2 * cls.INPUT_DIM,))
        selected = row_evidence[rows]
        return torch.cat(
            (
                selected.mean(dim=0),
                selected.std(dim=0, unbiased=False),
            ),
            dim=0,
        )

    def _decision_common_mode_output(
        self,
        name: str,
        row_evidence: torch.Tensor,
        valid_rows: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if name not in self.decision_common_mode_gates:
            return {
                "multiplier": row_evidence.new_ones(()),
                "logits": row_evidence.new_empty((0,)),
                "pooled_evidence": row_evidence.new_empty((0,)),
            }
        gate = self.decision_common_mode_gates[name]
        pooled = (
            self._pooled_full_decision_common_mode_evidence(
                row_evidence,
                valid_rows,
            )
            if self.decision_common_mode_full_evidence
            else self._pooled_decision_common_mode_evidence(
                row_evidence,
                valid_rows,
            )
        )
        raw = gate(pooled).reshape(-1)
        if self.decision_common_mode_multiplier_grid:
            grid = row_evidence.new_tensor(
                self.decision_common_mode_multiplier_grid
            )
            identity_index = self.decision_common_mode_multiplier_grid.index(1.0)
            # A fixed, tiny identity prior makes a zero-initialized new gate
            # reproduce its parent checkpoint exactly.  Learned logits must
            # explicitly defeat that prior before deployment changes a score.
            prior = F.one_hot(
                torch.tensor(identity_index, device=raw.device),
                num_classes=len(self.decision_common_mode_multiplier_grid),
            ).to(dtype=raw.dtype) * 1.0e-6
            logits = raw + prior
            multiplier = grid[torch.argmax(logits)]
        else:
            logits = raw
            raw_shrink = raw.reshape(()).clamp(0.0, 1.0)
            multiplier = 1.0 - (
                1.0 - self.decision_common_mode_minimum_multiplier
            ) * raw_shrink
        return {
            "multiplier": multiplier,
            "logits": logits,
            "pooled_evidence": pooled,
        }

    def forward_with_diagnostics(
        self,
        nominal_parent_score: torch.Tensor,
        robot_resources: torch.Tensor,
        nominal_score_without_head: Mapping[str, torch.Tensor],
        nominal_effect: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor,
    ) -> tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        lower = math.log(self.minimum)
        upper = math.log(self.maximum)
        mask = self._resolved_mask(nominal_parent_score, valid_mask)
        valid_rows = mask.any(dim=1)
        scales: Dict[str, torch.Tensor] = {}
        diagnostics: Dict[str, Dict[str, torch.Tensor]] = {}
        for name in CONSEQUENCE_NAMES:
            if name not in nominal_score_without_head or name not in nominal_effect:
                raise ValueError(
                    f"centered boundary evidence missing {name!r}"
                )
            evidence = self._boundary_evidence(
                nominal_parent_score,
                nominal_score_without_head[name],
                nominal_effect[name],
                robot_resources,
                mask,
                dynamic_column_pressure=True,
            )
            raw_row = self.log_scale_gates[name](evidence).squeeze(-1)
            common = self._decision_common_mode_output(
                name,
                evidence,
                valid_rows,
            )
            row_mean = (
                raw_row[valid_rows].mean()
                if bool(valid_rows.any())
                else raw_row.new_zeros(())
            )
            centered_row = torch.where(
                valid_rows,
                raw_row - row_mean,
                torch.zeros_like(raw_row),
            )
            row_adjustment = self._bounded_log_residual(
                centered_row,
                self.maximum_row_multiplier,
            )
            global_adjustment = self._bounded_log_residual(
                self.global_log_scale_offsets[name],
                self.maximum_global_multiplier,
            )
            pre_common_scale = torch.exp(
                (
                    math.log(self.initial_scales[name])
                    + global_adjustment
                    + row_adjustment
                ).clamp(lower, upper)
            )
            scales[name] = pre_common_scale * common["multiplier"]
            diagnostics[name] = {
                **common,
                "pre_common_scale": pre_common_scale,
            }
        return scales, diagnostics

    def forward(
        self,
        nominal_parent_score: torch.Tensor,
        robot_resources: torch.Tensor,
        nominal_score_without_head: Mapping[str, torch.Tensor],
        nominal_effect: Mapping[str, torch.Tensor],
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        scales, _ = self.forward_with_diagnostics(
            nominal_parent_score,
            robot_resources,
            nominal_score_without_head,
            nominal_effect,
            valid_mask,
        )
        return scales

    def contract(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "heads": list(CONSEQUENCE_NAMES),
            "parameterization": (
                "exp(clamp(log(nominal_scale)+bounded_global_log_offset+"
                "bounded_zero_mean_row_log_residual))"
            ),
            "minimum_scale": self.minimum,
            "maximum_scale": self.maximum,
            "initial_scales": dict(self.initial_scales),
            "input_dim": self.INPUT_DIM,
            "calibrator_type": (
                "per_head_centered_bounded_linear_assignment_boundary"
            ),
            "learned_parameter_count": sum(
                parameter.numel() for parameter in self.parameters()
            ),
            "global_multiplier_bounds": [
                1.0 / self.maximum_global_multiplier,
                self.maximum_global_multiplier,
            ],
            "row_multiplier_bounds": [
                1.0 / self.maximum_row_multiplier,
                self.maximum_row_multiplier,
            ],
            "row_log_adjustment_centering": "valid_robot_mean_per_decision",
            "global_and_row_scale_identifiable": True,
            "decision_common_mode": {
                "enabled": bool(self.decision_common_mode_heads),
                "heads": list(self.decision_common_mode_heads),
                "input_dim": (
                    2 * self.INPUT_DIM
                    if self.decision_common_mode_full_evidence
                    else self.COMMON_MODE_INPUT_DIM
                ),
                "evidence": (
                    [
                        "valid_robot_mean_full_masked_boundary_grid",
                        "valid_robot_population_std_full_masked_boundary_grid",
                    ]
                    if self.decision_common_mode_full_evidence
                    else [
                        "masked_mean_no_head_score_spread",
                        "masked_mean_consequence_effect_spread",
                        "masked_mean_maximum_absolute_consequence_effect",
                        "masked_mean_nominal_column_contention_margin",
                        "masked_mean_nominal_row_column_top_agreement",
                    ]
                ),
                "pooling": "valid_robot_mean_per_decision",
                "candidate_permutation_invariant": True,
                "robot_permutation_invariant": True,
                "bias_free": True,
                "identity_initialized": True,
                "amplification_allowed": False,
                "minimum_multiplier": (
                    self.decision_common_mode_minimum_multiplier
                ),
                "maximum_multiplier": 1.0,
                "multiplier_grid": list(
                    self.decision_common_mode_multiplier_grid
                ),
                "quantized_deployment": bool(
                    self.decision_common_mode_multiplier_grid
                ),
                "full_boundary_evidence": (
                    self.decision_common_mode_full_evidence
                ),
                "exact_linear_decision_multiplier_effect": True,
                "exact_sparse_bypass_allowed": bool(
                    self.decision_common_mode_heads
                    and self.decision_common_mode_minimum_multiplier == 0.0
                ),
            },
            "uses_high_dimensional_score_context": False,
            "uses_scene_identity": False,
            "candidate_invariant_within_robot_head": True,
            "scale_grid_semantics": "multiplier_of_nominal_contribution",
            "column_pressure_recomputed_at_each_grid_multiplier": True,
            "scale_grid": list(CALIBRATION_SCALE_GRID),
            "exact_linear_row_scale_effect": True,
            "decision_valid_mask_required": True,
            "invalid_candidates_excluded_from_evidence": True,
        }


class ConsequenceConditionedScoreHead(nn.Module):
    """Learn a bounded final-score residual from context and four heads."""

    def __init__(
        self,
        *,
        context_dim: int,
        hidden_dim: int = 192,
        scales: Optional[Mapping[str, float]] = None,
        detach_consequences: bool = True,
        residual_bound: float = 2.0,
        architecture: str = "monotonic_context_v1",
        initial_sensitivities: Optional[Mapping[str, float]] = None,
        teacher_aligned_normalization: bool = False,
        boundary_maximum_global_multiplier: float = 1.25,
        boundary_maximum_row_multiplier: float = 1.25,
        boundary_decision_common_mode_heads: Sequence[str] = (),
        boundary_decision_common_mode_minimum_multiplier: float = 1.0,
        boundary_decision_common_mode_multiplier_grid: Sequence[float] = (),
        boundary_decision_common_mode_full_evidence: bool = False,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.hidden_dim = int(hidden_dim)
        self.detach_consequences = bool(detach_consequences)
        self.residual_bound = float(residual_bound)
        self.architecture = str(architecture)
        self.teacher_aligned_normalization = bool(
            teacher_aligned_normalization
        )
        self.boundary_maximum_global_multiplier = float(
            boundary_maximum_global_multiplier
        )
        self.boundary_maximum_row_multiplier = float(
            boundary_maximum_row_multiplier
        )
        self.boundary_decision_common_mode_heads = tuple(
            str(name) for name in boundary_decision_common_mode_heads
        )
        self.boundary_decision_common_mode_minimum_multiplier = float(
            boundary_decision_common_mode_minimum_multiplier
        )
        self.boundary_decision_common_mode_multiplier_grid = tuple(
            float(value)
            for value in boundary_decision_common_mode_multiplier_grid
        )
        self.boundary_decision_common_mode_full_evidence = bool(
            boundary_decision_common_mode_full_evidence
        )
        if self.architecture not in {
            "monotonic_context_v1",
            "direct_monotonic_context_v2",
            "row_monotonic_context_v3",
            "isolated_row_monotonic_v4",
            "hybrid_row_monotonic_v5",
            "staged_hybrid_monotonic_v6",
            "reliability_sparse_monotonic_v7",
            "deconfounded_targeted_reliability_v10",
            TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE,
            STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
            STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
            ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }:
            raise ValueError(
                "unsupported consequence-conditioned ScoreHead architecture"
            )
        if self.context_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("context_dim and hidden_dim must be positive")
        if self.teacher_aligned_normalization and self.architecture not in {
            INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }:
            raise ValueError(
                "teacher-aligned consequence normalization requires an "
                "independent mask-aware ScoreHead architecture"
            )
        if not math.isfinite(self.residual_bound) or self.residual_bound <= 0.0:
            raise ValueError("residual_bound must be finite and positive")

        resolved_scales = dict(
            DEFAULT_CONSEQUENCE_SCALES if scales is None else scales
        )
        if set(resolved_scales) != set(CONSEQUENCE_NAMES):
            raise ValueError(
                "scales must contain exactly " + ", ".join(CONSEQUENCE_NAMES)
            )
        scale_values = []
        for name in CONSEQUENCE_NAMES:
            value = float(resolved_scales[name])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"scale for {name!r} must be finite and positive"
                )
            scale_values.append(value)
        self.register_buffer(
            "fixed_consequence_scales",
            torch.tensor(scale_values, dtype=torch.float32),
        )
        self.register_buffer(
            "consequence_signs",
            torch.tensor(
                [CONSEQUENCE_SIGNS[name] for name in CONSEQUENCE_NAMES],
                dtype=torch.float32,
            ),
        )
        self.register_buffer("anchored_switch_sensitivity", None)
        self.reliability_gates: Optional[nn.ModuleDict] = None
        self.targeted_global_calibration: Optional[
            PositiveGlobalConsequenceCalibration
        ] = None
        self.stable_leverage_calibration: Optional[nn.Module] = None
        self.independent_boundary_calibration: Optional[
            IndependentBoundaryConsequenceCalibration
        ] = None
        context_input_dim = self.context_dim + 1 + RESOURCE_DIM
        self.context_norm = nn.LayerNorm(self.context_dim)
        self.context_trunk = nn.Sequential(
            nn.Linear(context_input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.context_residual_head = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(self.context_residual_head.weight)
        nn.init.zeros_(self.context_residual_head.bias)
        self.initial_sensitivities: Dict[str, float] = {}
        if self.architecture == "monotonic_context_v1":
            self.feature_hidden_bias = nn.Linear(
                self.hidden_dim, self.hidden_dim
            )
            # Softplus makes both monotonic matrices strictly non-negative.
            self.feature_weight_raw = nn.Parameter(
                torch.full(
                    (len(CONSEQUENCE_NAMES), self.hidden_dim),
                    -3.0,
                    dtype=torch.float32,
                )
            )
            self.feature_output_weight_raw = nn.Parameter(
                torch.full((self.hidden_dim,), -3.0, dtype=torch.float32)
            )
            self.context_feature_gate = None
            self.isolated_row_feature_gates = None
        else:
            raw_sensitivities = dict(
                {
                    "coverage_gain": 1.0,
                    "travel_cost": 0.25,
                    "communication_risk": 3.0,
                    "target_switching_risk": 8.0,
                }
                if initial_sensitivities is None
                else initial_sensitivities
            )
            if set(raw_sensitivities) != set(CONSEQUENCE_NAMES):
                raise ValueError(
                    "initial sensitivities must contain every consequence"
                )
            values = []
            for name in CONSEQUENCE_NAMES:
                value = float(raw_sensitivities[name])
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(
                        "initial consequence sensitivities must be positive"
                    )
                self.initial_sensitivities[name] = value
                values.append(value)
            self.feature_hidden_bias = None
            self.register_parameter("feature_weight_raw", None)
            self.register_parameter("feature_output_weight_raw", None)
            inverse_softplus = torch.log(torch.expm1(torch.tensor(values)))
            if self.architecture == "isolated_row_monotonic_v4":
                self.context_feature_gate = None
                row_input_dim = self.context_dim + RESOURCE_DIM + 3
                self.isolated_row_feature_gates = nn.ModuleDict()
                for index, name in enumerate(CONSEQUENCE_NAMES):
                    gate = nn.Sequential(
                        nn.Linear(row_input_dim, self.hidden_dim),
                        nn.GELU(),
                        nn.Linear(self.hidden_dim, 1),
                    )
                    nn.init.zeros_(gate[-1].weight)
                    with torch.no_grad():
                        gate[-1].bias.fill_(inverse_softplus[index])
                    self.isolated_row_feature_gates[name] = gate
            elif self.architecture == "hybrid_row_monotonic_v5":
                self.context_feature_gate = nn.Linear(self.hidden_dim, 2)
                nn.init.zeros_(self.context_feature_gate.weight)
                with torch.no_grad():
                    self.context_feature_gate.bias.copy_(
                        inverse_softplus[:2]
                    )
                row_input_dim = self.context_dim + RESOURCE_DIM + 3
                self.isolated_row_feature_gates = nn.ModuleDict()
                for index, name in enumerate(CONSEQUENCE_NAMES[2:], start=2):
                    gate = nn.Sequential(
                        nn.Linear(row_input_dim, self.hidden_dim),
                        nn.GELU(),
                        nn.Linear(self.hidden_dim, 1),
                    )
                    nn.init.zeros_(gate[-1].weight)
                    with torch.no_grad():
                        gate[-1].bias.fill_(inverse_softplus[index])
                    self.isolated_row_feature_gates[name] = gate
            elif self.architecture in {
                "staged_hybrid_monotonic_v6",
                "reliability_sparse_monotonic_v7",
                "deconfounded_targeted_reliability_v10",
                TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE,
                STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
                STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
                ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
                INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
                CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
            }:
                self.context_feature_gate = nn.Linear(self.hidden_dim, 2)
                nn.init.zeros_(self.context_feature_gate.weight)
                with torch.no_grad():
                    self.context_feature_gate.bias.copy_(
                        inverse_softplus[:2]
                    )
                row_input_dim = self.context_dim + RESOURCE_DIM + 3
                comm_gate = nn.Sequential(
                    nn.Linear(row_input_dim, self.hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim, 1),
                )
                nn.init.zeros_(comm_gate[-1].weight)
                with torch.no_grad():
                    comm_gate[-1].bias.fill_(inverse_softplus[2])
                self.isolated_row_feature_gates = nn.ModuleDict(
                    {"communication_risk": comm_gate}
                )
                self.anchored_switch_sensitivity = torch.tensor(
                    values[3], dtype=torch.float32
                )
                if self.architecture == "reliability_sparse_monotonic_v7":
                    # Reliability deliberately excludes the 192-D learned
                    # row context: with only 100 train samples it can memorize
                    # scene identity and collapse on held-out scenes. Stable
                    # deployment evidence is resources + base statistics +
                    # this head's own bounded prediction statistics.
                    reliability_input_dim = RESOURCE_DIM + 3 + 4
                    reliability_hidden_dim = min(self.hidden_dim, 32)
                    self.reliability_gates = nn.ModuleDict()
                    for name in CONSEQUENCE_NAMES:
                        reliability_gate = nn.Sequential(
                            nn.Linear(
                                reliability_input_dim,
                                reliability_hidden_dim,
                            ),
                            nn.GELU(),
                            nn.Linear(reliability_hidden_dim, 1),
                        )
                        # 2*sigmoid(0) = 1 keeps the complete v6 score path
                        # bit-exact at initialization.
                        nn.init.zeros_(reliability_gate[-1].weight)
                        nn.init.zeros_(reliability_gate[-1].bias)
                        self.reliability_gates[name] = reliability_gate
                elif self.architecture == (
                    TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE
                ):
                    self.targeted_global_calibration = (
                        PositiveGlobalConsequenceCalibration()
                    )
                elif self.architecture in STABLE_LEVERAGE_CALIBRATION_ARCHITECTURES:
                    self.stable_leverage_calibration = (
                        StableLeverageConsequenceCalibration(
                            hidden_dim=(
                                8
                                if self.architecture
                                == STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE
                                else 0
                            )
                        )
                    )
                elif self.architecture == (
                    ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE
                ):
                    self.stable_leverage_calibration = (
                        AssignmentBoundaryConsequenceCalibration()
                    )
                elif self.architecture == (
                    MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE
                ):
                    self.stable_leverage_calibration = (
                        AssignmentBoundaryConsequenceCalibration(
                            mask_aware=True
                        )
                    )
                elif self.architecture == (
                    INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE
                ):
                    # Retain the v14/v15 module solely so an accepted parent
                    # checkpoint loads without dropping tensors.  v16 never
                    # calls it; only the four independent log-scales below are
                    # trainable in the calibration stage.
                    self.stable_leverage_calibration = (
                        AssignmentBoundaryConsequenceCalibration(
                            mask_aware=True
                        )
                    )
                elif self.architecture == (
                    INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE
                ):
                    self.stable_leverage_calibration = (
                        AssignmentBoundaryConsequenceCalibration(
                            mask_aware=True
                        )
                    )
                elif self.architecture == CENTERED_BOUNDARY_LINEAR_ARCHITECTURE:
                    self.stable_leverage_calibration = (
                        AssignmentBoundaryConsequenceCalibration(
                            mask_aware=True
                        )
                    )
                elif self.architecture == (
                    "deconfounded_targeted_reliability_v10"
                ):
                    reliability_input_dim = row_input_dim + 4
                    reliability_hidden_dim = min(self.hidden_dim, 16)
                    self.reliability_gates = nn.ModuleDict()
                    for name in (
                        "travel_cost",
                        "communication_risk",
                    ):
                        reliability_gate = nn.Sequential(
                            nn.Linear(
                                reliability_input_dim,
                                reliability_hidden_dim,
                            ),
                            nn.GELU(),
                            nn.Dropout(0.10),
                            nn.Linear(reliability_hidden_dim, 1),
                        )
                        nn.init.zeros_(reliability_gate[-1].weight)
                        nn.init.zeros_(reliability_gate[-1].bias)
                        self.reliability_gates[name] = reliability_gate
            else:
                self.isolated_row_feature_gates = None
                self.context_feature_gate = nn.Linear(
                    self.hidden_dim, len(CONSEQUENCE_NAMES)
                )
                nn.init.zeros_(self.context_feature_gate.weight)
                with torch.no_grad():
                    self.context_feature_gate.bias.copy_(inverse_softplus)

        self.independent_log_scales: Optional[nn.ParameterDict] = None
        if self.architecture == INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE:
            self.independent_log_scales = nn.ParameterDict(
                {
                    name: nn.Parameter(
                        torch.tensor(
                            math.log(self.initial_sensitivities[name]),
                            dtype=torch.float32,
                        )
                    )
                    for name in CONSEQUENCE_NAMES
                }
            )
        elif self.architecture == INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE:
            self.independent_boundary_calibration = (
                IndependentBoundaryConsequenceCalibration(
                    self.initial_sensitivities
                )
            )
        elif self.architecture == CENTERED_BOUNDARY_LINEAR_ARCHITECTURE:
            self.independent_boundary_calibration = (
                CenteredBoundaryConsequenceCalibration(
                    self.initial_sensitivities,
                    maximum_global_multiplier=(
                        self.boundary_maximum_global_multiplier
                    ),
                    maximum_row_multiplier=self.boundary_maximum_row_multiplier,
                    decision_common_mode_heads=(
                        self.boundary_decision_common_mode_heads
                    ),
                    decision_common_mode_minimum_multiplier=(
                        self.boundary_decision_common_mode_minimum_multiplier
                    ),
                    decision_common_mode_multiplier_grid=(
                        self.boundary_decision_common_mode_multiplier_grid
                    ),
                    decision_common_mode_full_evidence=(
                        self.boundary_decision_common_mode_full_evidence
                    ),
                )
            )

    @property
    def scales(self) -> Dict[str, float]:
        values = self.fixed_consequence_scales.detach().cpu().tolist()
        return {
            name: float(values[index])
            for index, name in enumerate(CONSEQUENCE_NAMES)
        }

    def _independent_positive_scales(self) -> Dict[str, torch.Tensor]:
        if self.independent_log_scales is None:
            raise RuntimeError(
                "independent monotonic scales were not constructed"
            )
        lower = math.log(0.05)
        upper = math.log(20.0)
        return {
            name: torch.exp(value.clamp(lower, upper))
            for name, value in self.independent_log_scales.items()
        }

    def contract(self) -> Dict[str, Any]:
        independent = self.architecture in {
            INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }
        boundary_linear = self.architecture in {
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }
        centered_boundary = self.architecture == (
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE
        )
        mask_aware = self.architecture in {
            MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }
        feature_normalization = (
            {
                "coverage_gain": "positive_tanh",
                "travel_cost": "row_minmax",
                "communication_risk": "probability_identity",
                "target_switching_risk": "probability_identity",
            }
            if self.architecture in {
                "row_monotonic_context_v3",
                "isolated_row_monotonic_v4",
                "hybrid_row_monotonic_v5",
                "staged_hybrid_monotonic_v6",
                "reliability_sparse_monotonic_v7",
                "deconfounded_targeted_reliability_v10",
                TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE,
                STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
                STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
                ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
                INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
                CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
            }
            else dict(CONSEQUENCE_TRANSFORMS)
        )
        if self.teacher_aligned_normalization:
            feature_normalization = {
                **feature_normalization,
                "coverage_gain": "row_minmax",
                "travel_cost": "row_minmax",
            }
        if centered_boundary:
            consequence_gate_scope = (
                "four_independent_centered_bounded_boundary_row_scales"
            )
        elif boundary_linear:
            consequence_gate_scope = (
                "four_independent_masked_boundary_linear_row_scales"
            )
        elif independent:
            consequence_gate_scope = (
                "four_independent_global_positive_checkpoint_scales"
            )
        elif self.architecture in {
            ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
        }:
            consequence_gate_scope = (
                "frozen_v6_exact_effects_with_assignment_boundary_row_scales"
            )
        elif self.architecture in STABLE_LEVERAGE_CALIBRATION_ARCHITECTURES:
            consequence_gate_scope = (
                "frozen_v6_paths_with_stable_row_leverage_scales"
            )
        elif self.architecture == TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE:
            consequence_gate_scope = (
                "frozen_v6_paths_with_positive_travel_comm_global_scales"
            )
        elif self.architecture == "deconfounded_targeted_reliability_v10":
            consequence_gate_scope = (
                "deconfounded_v6_paths_with_targeted_travel_comm_reliability"
            )
        elif self.architecture == "reliability_sparse_monotonic_v7":
            consequence_gate_scope = (
                "v6_paths_with_independent_sparse_reliability"
            )
        elif self.architecture == "staged_hybrid_monotonic_v6":
            consequence_gate_scope = (
                "shared_gain_travel_isolated_comm_anchored_switch"
            )
        elif self.architecture == "hybrid_row_monotonic_v5":
            consequence_gate_scope = (
                "shared_gain_travel_isolated_comm_switch"
            )
        elif self.architecture == "isolated_row_monotonic_v4":
            consequence_gate_scope = "robot_row_isolated_per_head"
        elif self.architecture == "row_monotonic_context_v3":
            consequence_gate_scope = "robot_row_shared"
        else:
            consequence_gate_scope = "candidate_pair"
        if boundary_linear:
            reliability_inputs = [
                "robot_resources",
                "nominal_score_without_head",
                "nominal_consequence_effect",
                "candidate_margin_at_nominal_multiplier_grid",
                "dynamic_cross_robot_column_pressure_at_multiplier_grid",
            ]
        elif self.architecture in {
            ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
        }:
            reliability_inputs = [
                "robot_resources",
                "exact_parent_score_without_head",
                "exact_parent_unit_leave_one_out_effect",
                "candidate_margin_at_scale_grid",
                "cross_robot_column_pressure_at_scale_grid",
            ]
        elif self.architecture in STABLE_LEVERAGE_CALIBRATION_ARCHITECTURES:
            reliability_inputs = [
                "robot_resources",
                "base_score_statistics",
                "own_consequence_row_statistics",
                "base_consequence_rank_correlation",
                "base_top_vs_consequence_best_gap",
                "cross_robot_pooled_stable_evidence",
            ]
        elif self.architecture == "deconfounded_targeted_reliability_v10":
            reliability_inputs = [
                "detached_row_context",
                "robot_resources",
                "base_score_statistics",
                "own_consequence_row_statistics",
            ]
        elif self.architecture == "reliability_sparse_monotonic_v7":
            reliability_inputs = [
                "robot_resources",
                "base_score_statistics",
                "own_consequence_row_statistics",
            ]
        else:
            reliability_inputs = []
        return {
            "schema": AUDIT_SCHEMA,
            "consequence_names": list(CONSEQUENCE_NAMES),
            "consequence_signs": dict(CONSEQUENCE_SIGNS),
            "transform_by_consequence": dict(CONSEQUENCE_TRANSFORMS),
            "feature_normalization": feature_normalization,
            "teacher_aligned_normalization": (
                self.teacher_aligned_normalization
            ),
            "fixed_scales": self.scales,
            "detach_consequences": bool(self.detach_consequences),
            "fusion_location": "inside_collaborative_scorer_final_score_head",
            "model_external_rerank_required": False,
            "score_architecture": {
                "type": (
                    "independent_masked_monotonic_consequence_score_head"
                    if independent
                    else "monotonic_consequence_conditioned_score_head"
                ),
                "architecture": self.architecture,
                "context": (
                    "none_for_independent_calibration"
                    if independent
                    else "score_mid_pair_representation"
                ),
                "base_score_input": True,
                "robot_resources_input": boundary_linear or not independent,
                "consequence_features_input": list(CONSEQUENCE_NAMES),
                "hidden_dim": self.hidden_dim,
                "residual_bound": self.residual_bound,
                "fixed_per_head_output_weights": False,
                "manual_rank_rerank": False,
                "context_residual_zero_initialized": True,
                "monotonic_in_signed_desirability": True,
                "nonlinear_feature_context_interactions": not independent,
                "positive_weight_parameterization": (
                    "exp(clamp(log(nominal_scale)+bounded_global_offset+"
                    "bounded_centered_linear(evidence)))"
                    "*bounded_decision_safety_multiplier"
                    if centered_boundary
                    and bool(self.boundary_decision_common_mode_heads)
                    else "exp(clamp(log(nominal_scale)+bounded_global_offset+"
                    "bounded_centered_linear(evidence)))"
                    if centered_boundary
                    else "exp(clamp(log(nominal_scale)+linear(evidence)))"
                    if boundary_linear
                    else "exp(clamp(global_log_scale))"
                    if independent
                    else "softplus(raw)"
                ),
                "targeted_global_calibration": (
                    self.targeted_global_calibration.contract()
                    if self.targeted_global_calibration is not None
                    else {"enabled": False}
                ),
                "stable_leverage_calibration": (
                    {
                        "enabled": False,
                        "retained_for_parent_checkpoint_compatibility": True,
                    }
                    if independent
                    else self.stable_leverage_calibration.contract()
                    if self.stable_leverage_calibration is not None
                    else {"enabled": False}
                ),
                "reliability_parameterization": (
                    "exp(clamp(bounded_global+bounded_centered_boundary))"
                    "*one_sided_decision_common_mode"
                    if centered_boundary
                    and bool(self.boundary_decision_common_mode_heads)
                    else "exp(clamp(bounded_global+bounded_centered_boundary))"
                    if centered_boundary
                    else "exp(clamp(linear(masked_assignment_boundary_evidence)))"
                    if boundary_linear
                    else "exp(clamp(global_log_scale))"
                    if independent
                    else "exp(clamp(calibrator(assignment_boundary_evidence)))"
                    if self.architecture
                    in {
                        ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                        MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                    }
                    else (
                    "exp(clamp(calibrator(stable_leverage_evidence)))"
                    if self.architecture
                    in STABLE_LEVERAGE_CALIBRATION_ARCHITECTURES
                    else (
                        "ste_sparse_floor(2 * sigmoid(contextual_residual))"
                        if self.architecture
                        == "deconfounded_targeted_reliability_v10"
                        else (
                            "ste_sparse_floor(2 * sigmoid(stable_evidence_residual))"
                            if self.architecture
                            == "reliability_sparse_monotonic_v7"
                            else None
                        )
                    )
                    )
                ),
                "reliability_can_be_exact_zero": (
                    (
                        centered_boundary
                        and bool(self.boundary_decision_common_mode_heads)
                        and self.boundary_decision_common_mode_minimum_multiplier
                        == 0.0
                    )
                    or self.architecture
                    in {
                        "reliability_sparse_monotonic_v7",
                        "deconfounded_targeted_reliability_v10",
                    }
                ),
                "reliability_inputs": reliability_inputs,
                "independent_global_scales": (
                    {}
                    if self.independent_log_scales is None
                    else {
                        name: float(
                            torch.exp(
                                value.detach().clamp(
                                    math.log(0.05), math.log(20.0)
                                )
                            ).cpu()
                        )
                        for name, value in self.independent_log_scales.items()
                    }
                ),
                "independent_trainable_parameter_count": (
                    sum(
                        value.numel()
                        for value in self.independent_boundary_calibration.parameters()
                    )
                    if self.independent_boundary_calibration is not None
                    else 0
                    if self.independent_log_scales is None
                    else sum(
                        value.numel()
                        for value in self.independent_log_scales.parameters()
                    )
                ),
                "independent_boundary_calibration": (
                    self.independent_boundary_calibration.contract()
                    if self.independent_boundary_calibration is not None
                    else {"enabled": False}
                ),
                "initial_sensitivities": dict(self.initial_sensitivities),
                "consequence_gate_scope": consequence_gate_scope,
                "residual_bound_scope": (
                    "not_used_independent_additive_contributions"
                    if independent
                    else "context_gain_travel_joint_only"
                    if self.architecture in {
                        "staged_hybrid_monotonic_v6",
                        "reliability_sparse_monotonic_v7",
                        "deconfounded_targeted_reliability_v10",
                        TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE,
                        STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
                        STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
                        ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                        MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                    }
                    else (
                        "context_residual_only"
                        if self.architecture in {
                            "isolated_row_monotonic_v4",
                            "hybrid_row_monotonic_v5",
                        }
                        else "joint_context_and_consequence_residual"
                    )
                ),
                "anchored_sensitivities": (
                    {"target_switching_risk": self.initial_sensitivities[
                        "target_switching_risk"
                    ]}
                    if self.architecture in {
                        "staged_hybrid_monotonic_v6",
                        "reliability_sparse_monotonic_v7",
                        "deconfounded_targeted_reliability_v10",
                        TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE,
                        STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
                        STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
                        ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                        MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                    }
                    else {}
                ),
            },
            "intervention": {
                "mode": (
                    "exact_independent_contribution_bypass"
                    if independent
                    else "same_network_recompute_with_one_feature_neutralized"
                ),
                "same_checkpoint": True,
                "other_inputs_fixed": True,
                "additive_reconstruction_assumed": independent,
                "all_features_neutralized_counterfactual": True,
            },
            "decision_valid_mask": {
                "required": mask_aware,
                "invalid_candidates_excluded_before_normalization": mask_aware,
                "invalid_candidates_excluded_from_row_pooling": mask_aware,
                "invalid_candidates_excluded_from_assignment_evidence": mask_aware,
            },
        }

    @staticmethod
    def _pair_tensor(
        value: Any, *, name: str, expected_shape: torch.Size
    ) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape {tuple(expected_shape)}, "
                f"got {tuple(value.shape)}"
            )
        if not torch.is_floating_point(value) or not bool(
            torch.isfinite(value).all()
        ):
            raise ValueError(f"{name} must be finite floating point")
        return value

    @staticmethod
    def _resolved_decision_mask(
        value: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if valid_mask is None:
            return torch.ones_like(value, dtype=torch.bool)
        mask = torch.as_tensor(
            valid_mask,
            device=value.device,
            dtype=torch.bool,
        )
        if tuple(mask.shape) != tuple(value.shape):
            raise ValueError("decision valid_mask must match base_score")
        return mask

    @staticmethod
    def _masked_row_mean(
        value: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = valid_mask.to(device=value.device, dtype=torch.bool)
        expanded = mask
        while expanded.dim() < value.dim():
            expanded = expanded.unsqueeze(-1)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(value.dtype)
        while count.dim() < value.dim():
            count = count.unsqueeze(-1)
        return torch.where(
            expanded, value, torch.zeros_like(value)
        ).sum(dim=1, keepdim=True) / count

    @staticmethod
    def _masked_base_statistics(
        value: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = valid_mask.to(device=value.device, dtype=torch.bool)
        count = mask.sum(dim=1).clamp_min(1).to(value.dtype)
        masked = torch.where(mask, value, torch.zeros_like(value))
        mean = masked.sum(dim=1) / count
        centered = torch.where(
            mask,
            value - mean.unsqueeze(1),
            torch.zeros_like(value),
        )
        std = (centered.square().sum(dim=1) / count).sqrt()
        minimum = torch.where(
            mask, value, torch.full_like(value, torch.inf)
        ).amin(dim=1)
        maximum = torch.where(
            mask, value, torch.full_like(value, -torch.inf)
        ).amax(dim=1)
        has_valid = mask.any(dim=1)
        minimum = torch.where(has_valid, minimum, torch.zeros_like(minimum))
        maximum = torch.where(has_valid, maximum, torch.zeros_like(maximum))
        return torch.stack((mean, std, maximum - minimum), dim=-1)

    @classmethod
    def _row_minmax(
        cls,
        value: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Normalize candidate magnitudes independently for every robot row."""

        mask = cls._resolved_decision_mask(value, valid_mask)
        minimum = torch.where(
            mask, value, torch.full_like(value, torch.inf)
        ).amin(dim=1, keepdim=True)
        maximum = torch.where(
            mask, value, torch.full_like(value, -torch.inf)
        ).amax(dim=1, keepdim=True)
        span = maximum - minimum
        usable = (
            mask.any(dim=1, keepdim=True)
            & torch.isfinite(span)
            & (span >= 1.0e-8)
        )
        normalized = (value - minimum) / torch.where(
            usable, span, torch.ones_like(span)
        )
        return torch.where(
            mask & usable.expand_as(value),
            normalized.clamp(0.0, 1.0),
            0.0,
        )

    def _detached_row_gate_input(
        self,
        base_score: torch.Tensor,
        score_context: torch.Tensor,
        robot_resources: torch.Tensor,
    ) -> torch.Tensor:
        """Build causal robot-row context without updating frozen producers."""

        raw_context = score_context.to(
            device=base_score.device, dtype=base_score.dtype
        ).detach()
        normalized_row_context = torch.nn.functional.layer_norm(
            raw_context, (self.context_dim,)
        ).mean(dim=1)
        detached_base = base_score.detach()
        base_statistics = torch.stack(
            (
                detached_base.mean(dim=1),
                detached_base.std(dim=1, unbiased=False),
                detached_base.amax(dim=1) - detached_base.amin(dim=1),
            ),
            dim=-1,
        )
        return torch.cat(
            (
                normalized_row_context,
                robot_resources.to(
                    device=base_score.device, dtype=base_score.dtype
                ).detach(),
                base_statistics,
            ),
            dim=-1,
        )

    def _sparse_reliabilities(
        self,
        base_score: torch.Tensor,
        score_context: torch.Tensor,
        robot_resources: torch.Tensor,
        consequence_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return non-negative per-row reliability for each physical head.

        Each gate sees only its own detached consequence statistics, so one
        head cannot suppress or amplify another. The result is computed once
        from the full forward pass and held fixed for exact LOO recomputation.
        """

        if self.reliability_gates is None:
            raise RuntimeError("sparse reliability gates were not constructed")
        full_row_context = self._detached_row_gate_input(
            base_score, score_context, robot_resources
        )
        gate_row_evidence = (
            full_row_context
            if self.architecture
            == "deconfounded_targeted_reliability_v10"
            else full_row_context[:, self.context_dim :]
        )
        reliabilities = []
        for index, name in enumerate(CONSEQUENCE_NAMES):
            if name not in self.reliability_gates:
                reliabilities.append(
                    consequence_features.new_ones(
                        consequence_features.shape[0]
                    )
                )
                continue
            magnitude = consequence_features[..., index].detach().abs()
            statistics = torch.stack(
                (
                    magnitude.mean(dim=1),
                    magnitude.std(dim=1, unbiased=False),
                    magnitude.amax(dim=1) - magnitude.amin(dim=1),
                    magnitude.amax(dim=1),
                ),
                dim=-1,
            )
            gate_input = torch.cat(
                (gate_row_evidence, statistics), dim=-1
            )
            residual = self.reliability_gates[name](gate_input).squeeze(-1)
            dense_reliability = 2.0 * torch.sigmoid(residual)
            sparse_reliability = torch.where(
                dense_reliability >= 0.10,
                dense_reliability,
                torch.zeros_like(dense_reliability),
            )
            # Straight-through sparsification: forward can be exactly zero,
            # while the dense sigmoid gradient allows a suppressed row to
            # recover when later train evidence marks the head non-harmful.
            reliability = dense_reliability + (
                sparse_reliability - dense_reliability
            ).detach()
            reliabilities.append(reliability)
        return torch.stack(reliabilities, dim=-1).unsqueeze(1)

    def _stable_leverage_reliabilities(
        self,
        base_score: torch.Tensor,
        robot_resources: torch.Tensor,
        consequence_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return positive row scales while leaving Gain/Switch at one."""

        if self.stable_leverage_calibration is None:
            raise RuntimeError(
                "stable leverage calibration module was not constructed"
            )
        targeted = self.stable_leverage_calibration(
            base_score,
            robot_resources,
            consequence_features,
        )
        one = base_score.new_ones((base_score.shape[0],))
        by_name = {
            "coverage_gain": one,
            "travel_cost": targeted["travel_cost"],
            "communication_risk": targeted["communication_risk"],
            "target_switching_risk": one,
        }
        return torch.stack(
            tuple(by_name[name] for name in CONSEQUENCE_NAMES), dim=-1
        ).unsqueeze(1)

    def _assignment_boundary_reliabilities(
        self,
        parent_score: torch.Tensor,
        robot_resources: torch.Tensor,
        parent_counterfactuals: Mapping[str, torch.Tensor],
        parent_effects: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return exact-effect row scales while Gain/Switch stay at one."""

        if not isinstance(
            self.stable_leverage_calibration,
            AssignmentBoundaryConsequenceCalibration,
        ):
            raise RuntimeError(
                "assignment-boundary calibration module was not constructed"
            )
        targeted = self.stable_leverage_calibration(
            parent_score,
            robot_resources,
            parent_counterfactuals,
            parent_effects,
            valid_mask,
        )
        one = parent_score.new_ones((parent_score.shape[0],))
        by_name = {
            "coverage_gain": one,
            "travel_cost": targeted["travel_cost"],
            "communication_risk": targeted["communication_risk"],
            "target_switching_risk": one,
        }
        return torch.stack(
            tuple(by_name[name] for name in CONSEQUENCE_NAMES), dim=-1
        ).unsqueeze(1)

    def _evaluate(
        self,
        base_score: torch.Tensor,
        score_context: torch.Tensor,
        robot_resources: torch.Tensor,
        consequence_features: torch.Tensor,
        reliability_by_head: Optional[torch.Tensor] = None,
        targeted_global_scales: Optional[Mapping[str, torch.Tensor]] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask_aware = self.architecture in {
            MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }
        decision_mask = self._resolved_decision_mask(
            base_score,
            valid_mask if mask_aware else None,
        )
        resources = robot_resources.to(
            device=base_score.device, dtype=base_score.dtype
        ).unsqueeze(1).expand(-1, base_score.shape[1], -1)
        context = self.context_norm(
            score_context.to(device=base_score.device, dtype=base_score.dtype)
        )
        context_inputs = torch.cat(
            (
                context,
                base_score.unsqueeze(-1),
                resources,
            ),
            dim=-1,
        )
        context_state = self.context_trunk(context_inputs)
        context_residual = self.context_residual_head(
            context_state
        ).squeeze(-1)
        if self.architecture == "monotonic_context_v1":
            assert self.feature_hidden_bias is not None
            assert self.feature_weight_raw is not None
            assert self.feature_output_weight_raw is not None
            hidden_bias = self.feature_hidden_bias(context_state)
            feature_weights = torch.nn.functional.softplus(
                self.feature_weight_raw
            ).to(device=base_score.device, dtype=base_score.dtype)
            output_weights = torch.nn.functional.softplus(
                self.feature_output_weight_raw
            ).to(device=base_score.device, dtype=base_score.dtype)
            feature_hidden = torch.nn.functional.softplus(
                hidden_bias
                + torch.einsum(
                    "nmk,kh->nmh", consequence_features, feature_weights
                )
            )
            neutral_hidden = torch.nn.functional.softplus(hidden_bias)
            feature_residual = (
                (feature_hidden - neutral_hidden) * output_weights
            ).sum(dim=-1) / math.sqrt(float(self.hidden_dim))
            residual_input = context_residual + feature_residual
            residual = self.residual_bound * torch.tanh(residual_input)
        elif self.architecture in {
            "direct_monotonic_context_v2",
            "row_monotonic_context_v3",
        }:
            assert self.context_feature_gate is not None
            gate_context = context_state
            if self.architecture == "row_monotonic_context_v3":
                gate_context = context_state.mean(dim=1, keepdim=True).expand(
                    -1, context_state.shape[1], -1
                )
            contextual_sensitivity = torch.nn.functional.softplus(
                self.context_feature_gate(gate_context)
            )
            feature_residual = (
                consequence_features * contextual_sensitivity
            ).sum(dim=-1)
            # Divide by the declared bound inside tanh so the v2 head is
            # locally identity-scaled instead of multiplying two tiny gates.
            residual_input = (
                context_residual + feature_residual
            ) / self.residual_bound
            residual = self.residual_bound * torch.tanh(residual_input)
        elif self.architecture == "isolated_row_monotonic_v4":
            assert self.isolated_row_feature_gates is not None
            raw_context = score_context.to(
                device=base_score.device, dtype=base_score.dtype
            ).detach()
            normalized_row_context = torch.nn.functional.layer_norm(
                raw_context, (self.context_dim,)
            ).mean(dim=1)
            detached_base = base_score.detach()
            base_statistics = torch.stack(
                (
                    detached_base.mean(dim=1),
                    detached_base.std(dim=1, unbiased=False),
                    detached_base.amax(dim=1) - detached_base.amin(dim=1),
                ),
                dim=-1,
            )
            row_gate_input = torch.cat(
                (
                    normalized_row_context,
                    robot_resources.to(
                        device=base_score.device, dtype=base_score.dtype
                    ).detach(),
                    base_statistics,
                ),
                dim=-1,
            )
            sensitivities = torch.stack(
                tuple(
                    torch.nn.functional.softplus(
                        self.isolated_row_feature_gates[name](
                            row_gate_input
                        ).squeeze(-1)
                    )
                    for name in CONSEQUENCE_NAMES
                ),
                dim=-1,
            ).unsqueeze(1)
            feature_residual = (
                consequence_features * sensitivities
            ).sum(dim=-1)
            bounded_context_residual = self.residual_bound * torch.tanh(
                context_residual / self.residual_bound
            )
            residual = bounded_context_residual + feature_residual
        elif self.architecture == "hybrid_row_monotonic_v5":
            assert self.architecture == "hybrid_row_monotonic_v5"
            assert self.context_feature_gate is not None
            assert self.isolated_row_feature_gates is not None
            shared_gate_context = context_state.mean(dim=1, keepdim=True)
            shared_sensitivities = torch.nn.functional.softplus(
                self.context_feature_gate(shared_gate_context)
            )
            raw_context = score_context.to(
                device=base_score.device, dtype=base_score.dtype
            ).detach()
            normalized_row_context = torch.nn.functional.layer_norm(
                raw_context, (self.context_dim,)
            ).mean(dim=1)
            detached_base = base_score.detach()
            base_statistics = torch.stack(
                (
                    detached_base.mean(dim=1),
                    detached_base.std(dim=1, unbiased=False),
                    detached_base.amax(dim=1) - detached_base.amin(dim=1),
                ),
                dim=-1,
            )
            row_gate_input = torch.cat(
                (
                    normalized_row_context,
                    robot_resources.to(
                        device=base_score.device, dtype=base_score.dtype
                    ).detach(),
                    base_statistics,
                ),
                dim=-1,
            )
            isolated_sensitivities = torch.stack(
                tuple(
                    torch.nn.functional.softplus(
                        self.isolated_row_feature_gates[name](
                            row_gate_input
                        ).squeeze(-1)
                    )
                    for name in CONSEQUENCE_NAMES[2:]
                ),
                dim=-1,
            ).unsqueeze(1)
            sensitivities = torch.cat(
                (shared_sensitivities, isolated_sensitivities), dim=-1
            )
            feature_residual = (
                consequence_features * sensitivities
            ).sum(dim=-1)
            bounded_context_residual = self.residual_bound * torch.tanh(
                context_residual / self.residual_bound
            )
            residual = bounded_context_residual + feature_residual
        else:
            assert self.architecture in {
                "staged_hybrid_monotonic_v6",
                "reliability_sparse_monotonic_v7",
                "deconfounded_targeted_reliability_v10",
                STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
                STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
                ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE,
            }
            assert self.context_feature_gate is not None
            assert self.isolated_row_feature_gates is not None
            assert self.anchored_switch_sensitivity is not None
            if self.architecture in {
                "reliability_sparse_monotonic_v7",
                "deconfounded_targeted_reliability_v10",
                STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
                STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
                ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            }:
                expected_reliability_shape = (
                    base_score.shape[0],
                    1,
                    len(CONSEQUENCE_NAMES),
                )
                if (
                    reliability_by_head is None
                    or tuple(reliability_by_head.shape)
                    != expected_reliability_shape
                ):
                    raise ValueError(
                        "conditioned reliability must have shape "
                        + str(expected_reliability_shape)
                    )
                reliability = reliability_by_head.to(
                    device=base_score.device, dtype=base_score.dtype
                )
            else:
                reliability = base_score.new_ones(
                    (base_score.shape[0], 1, len(CONSEQUENCE_NAMES))
                )
            shared_gate_context = (
                self._masked_row_mean(context_state, decision_mask)
                if mask_aware
                else context_state.mean(dim=1, keepdim=True)
            )
            shared_sensitivities = torch.nn.functional.softplus(
                self.context_feature_gate(shared_gate_context)
            )
            gain_travel_terms = (
                consequence_features[..., :2]
                * shared_sensitivities
                * reliability[..., :2]
            )
            if self.architecture == TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE:
                if (
                    targeted_global_scales is None
                    or set(targeted_global_scales)
                    != set(TARGETED_GLOBAL_CALIBRATION_NAMES)
                ):
                    raise ValueError(
                        "v11 requires Travel/Comm targeted global scales"
                    )
                travel_scale = targeted_global_scales["travel_cost"].to(
                    device=base_score.device, dtype=base_score.dtype
                )
                gain_travel_terms = torch.stack(
                    (
                        gain_travel_terms[..., 0],
                        gain_travel_terms[..., 1] * travel_scale,
                    ),
                    dim=-1,
                )
            gain_travel_residual = gain_travel_terms.sum(dim=-1)
            bounded_shared_residual = self.residual_bound * torch.tanh(
                (context_residual + gain_travel_residual)
                / self.residual_bound
            )
            raw_context = score_context.to(
                device=base_score.device, dtype=base_score.dtype
            ).detach()
            normalized_row_context = torch.nn.functional.layer_norm(
                raw_context, (self.context_dim,)
            )
            normalized_row_context = (
                self._masked_row_mean(
                    normalized_row_context, decision_mask
                ).squeeze(1)
                if mask_aware
                else normalized_row_context.mean(dim=1)
            )
            detached_base = base_score.detach()
            base_statistics = (
                self._masked_base_statistics(
                    detached_base, decision_mask
                )
                if mask_aware
                else torch.stack(
                    (
                        detached_base.mean(dim=1),
                        detached_base.std(dim=1, unbiased=False),
                        detached_base.amax(dim=1)
                        - detached_base.amin(dim=1),
                    ),
                    dim=-1,
                )
            )
            row_gate_input = torch.cat(
                (
                    normalized_row_context,
                    robot_resources.to(
                        device=base_score.device, dtype=base_score.dtype
                    ).detach(),
                    base_statistics,
                ),
                dim=-1,
            )
            comm_sensitivity = torch.nn.functional.softplus(
                self.isolated_row_feature_gates["communication_risk"](
                    row_gate_input
                ).squeeze(-1)
            ).unsqueeze(1)
            comm_residual = (
                consequence_features[..., 2]
                * comm_sensitivity
                * reliability[..., 2]
            )
            if self.architecture == TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE:
                assert targeted_global_scales is not None
                comm_residual = comm_residual * targeted_global_scales[
                    "communication_risk"
                ].to(device=base_score.device, dtype=base_score.dtype)
            switch_sensitivity = self.anchored_switch_sensitivity.to(
                device=base_score.device, dtype=base_score.dtype
            )
            switch_residual = (
                consequence_features[..., 3]
                * switch_sensitivity
                * reliability[..., 3]
            )
            residual = (
                bounded_shared_residual + comm_residual + switch_residual
            )
        return base_score + residual, residual

    def forward(
        self,
        base_score: torch.Tensor,
        score_context: torch.Tensor,
        robot_resources: torch.Tensor,
        *,
        coverage_gain: torch.Tensor,
        travel_cost: torch.Tensor,
        communication_risk: torch.Tensor,
        target_switching_risk: torch.Tensor,
        target_switching_available: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        detach_consequences: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if not isinstance(base_score, torch.Tensor) or base_score.dim() != 2:
            raise ValueError("base_score must be a floating [N,M] tensor")
        if not torch.is_floating_point(base_score) or not bool(
            torch.isfinite(base_score).all()
        ):
            raise ValueError("base_score must be finite floating point")
        expected_context = (*base_score.shape, self.context_dim)
        if not isinstance(score_context, torch.Tensor) or tuple(
            score_context.shape
        ) != expected_context:
            raise ValueError(
                "score_context must have shape " + str(expected_context)
            )
        expected_resources = (base_score.shape[0], RESOURCE_DIM)
        if not isinstance(robot_resources, torch.Tensor) or tuple(
            robot_resources.shape
        ) != expected_resources:
            raise ValueError(
                "robot_resources must have shape " + str(expected_resources)
            )
        if not bool(torch.isfinite(score_context).all()) or not bool(
            torch.isfinite(robot_resources).all()
        ):
            raise ValueError("score context/resources must be finite")

        raw = {
            "coverage_gain": coverage_gain,
            "travel_cost": travel_cost,
            "communication_risk": communication_risk,
            "target_switching_risk": target_switching_risk,
        }
        for name, value in raw.items():
            self._pair_tensor(value, name=name, expected_shape=base_score.shape)
        switch_available = (
            torch.ones_like(base_score, dtype=torch.bool)
            if target_switching_available is None
            else torch.as_tensor(
                target_switching_available,
                device=base_score.device,
                dtype=torch.bool,
            )
        )
        if switch_available.shape != base_score.shape:
            raise ValueError("target_switching_available must match base_score")
        mask_aware = self.architecture in {
            MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }
        if mask_aware and valid_mask is None:
            raise ValueError(
                "masked consequence ScoreHead requires valid_mask"
            )
        decision_mask = self._resolved_decision_mask(
            base_score,
            valid_mask if mask_aware else None,
        )
        should_detach = (
            self.detach_consequences
            if detach_consequences is None
            else bool(detach_consequences)
        )
        scales = self.fixed_consequence_scales.to(
            device=base_score.device, dtype=base_score.dtype
        )
        signs = self.consequence_signs.to(
            device=base_score.device, dtype=base_score.dtype
        )
        bounded: Dict[str, torch.Tensor] = {}
        outcomes_for_score: Dict[str, torch.Tensor] = {}
        feature_columns = []
        for index, name in enumerate(CONSEQUENCE_NAMES):
            value = raw[name].to(device=base_score.device, dtype=base_score.dtype)
            if name == "target_switching_risk":
                value = torch.where(switch_available, value, torch.zeros_like(value))
            if should_detach:
                value = value.detach()
            outcomes_for_score[name] = value
            if (
                self.architecture in {
                    "row_monotonic_context_v3",
                    "isolated_row_monotonic_v4",
                    "hybrid_row_monotonic_v5",
                    "staged_hybrid_monotonic_v6",
                    "reliability_sparse_monotonic_v7",
                    "deconfounded_targeted_reliability_v10",
                    TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE,
                    STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE,
                    STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE,
                    ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                    MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
                    INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
                    INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
                    CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
                }
                and (
                    name == "travel_cost"
                    or (
                        self.teacher_aligned_normalization
                        and name == "coverage_gain"
                    )
                )
            ):
                magnitude = self._row_minmax(
                    value.clamp_min(0.0),
                    decision_mask if mask_aware else None,
                )
            elif CONSEQUENCE_TRANSFORMS[name] == "probability_identity":
                magnitude = value.clamp(0.0, 1.0)
            else:
                magnitude = torch.tanh(value.clamp_min(0.0) / scales[index])
            if mask_aware:
                magnitude = torch.where(
                    decision_mask,
                    magnitude,
                    torch.zeros_like(magnitude),
                )
            bounded[name] = magnitude
            feature_columns.append(signs[index] * magnitude)
        features = torch.stack(feature_columns, dim=-1)
        additive_contributions: Optional[Dict[str, torch.Tensor]] = None
        pre_common_additive_contributions: Dict[str, torch.Tensor] = {}
        decision_common_mode_diagnostics: Dict[
            str, Dict[str, torch.Tensor]
        ] = {}
        if self.architecture in {
            INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
            INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
            CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
        }:
            if self.architecture == INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE:
                positive_scales = self._independent_positive_scales()
            else:
                if self.independent_boundary_calibration is None:
                    raise RuntimeError(
                        "independent boundary calibration was not constructed"
                    )
                nominal_scales = {
                    name: base_score.new_tensor(
                        self.initial_sensitivities[name]
                    )
                    for name in CONSEQUENCE_NAMES
                }
                nominal_contributions = {
                    name: features[..., index] * nominal_scales[name]
                    for index, name in enumerate(CONSEQUENCE_NAMES)
                }
                nominal_parent_score = base_score
                for name in CONSEQUENCE_NAMES:
                    nominal_parent_score = (
                        nominal_parent_score + nominal_contributions[name]
                    )
                nominal_score_without_head = {
                    name: nominal_parent_score - nominal_contributions[name]
                    for name in CONSEQUENCE_NAMES
                }
                if isinstance(
                    self.independent_boundary_calibration,
                    CenteredBoundaryConsequenceCalibration,
                ):
                    (
                        positive_scales,
                        decision_common_mode_diagnostics,
                    ) = self.independent_boundary_calibration.forward_with_diagnostics(
                        nominal_parent_score,
                        robot_resources,
                        nominal_score_without_head,
                        nominal_contributions,
                        decision_mask,
                    )
                else:
                    positive_scales = self.independent_boundary_calibration(
                        nominal_parent_score,
                        robot_resources,
                        nominal_score_without_head,
                        nominal_contributions,
                        decision_mask,
                    )
            independent_contributions = {
                name: features[..., index]
                * (
                    positive_scales[name]
                    .to(device=base_score.device, dtype=base_score.dtype)
                    .reshape(-1, 1)
                    if positive_scales[name].dim() > 0
                    else positive_scales[name].to(
                        device=base_score.device,
                        dtype=base_score.dtype,
                    )
                )
                for index, name in enumerate(CONSEQUENCE_NAMES)
            }
            if decision_common_mode_diagnostics:
                pre_common_additive_contributions = {
                    name: features[..., index]
                    * decision_common_mode_diagnostics[name][
                        "pre_common_scale"
                    ].reshape(-1, 1)
                    for index, name in enumerate(CONSEQUENCE_NAMES)
                }
            additive_contributions = independent_contributions
            score = base_score
            for name in CONSEQUENCE_NAMES:
                score = score + independent_contributions[name]
            counterfactuals = {}
            for disabled_name in CONSEQUENCE_NAMES:
                counterfactual = base_score
                for name in CONSEQUENCE_NAMES:
                    if name != disabled_name:
                        counterfactual = (
                            counterfactual + independent_contributions[name]
                        )
                counterfactuals[disabled_name] = counterfactual
            effects = {
                name: score - counterfactuals[name]
                for name in CONSEQUENCE_NAMES
            }
            score_without_all_consequences = base_score
            residual = score - base_score
            scale_rows = torch.stack(
                tuple(
                    positive_scales[name]
                    .to(device=base_score.device, dtype=base_score.dtype)
                    .expand(base_score.shape[0])
                    for name in CONSEQUENCE_NAMES
                ),
                dim=-1,
            )
            reliability = scale_rows.unsqueeze(1)
            targeted_global_scales = None
        elif self.architecture in {
            ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
            MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE,
        }:
            # First reproduce the frozen v6 parent exactly at unit leverage.
            # Calibration then scales the parent's exact causal LOO effects;
            # this keeps Gain/Switch invariant and makes Travel/Comm scale
            # targets exact instead of linearizing through the shared tanh.
            parent_reliability = base_score.new_ones(
                (base_score.shape[0], 1, len(CONSEQUENCE_NAMES))
            )
            parent_score, _ = self._evaluate(
                base_score,
                score_context,
                robot_resources,
                features,
                parent_reliability,
                None,
                decision_mask if mask_aware else None,
            )
            parent_counterfactuals: Dict[str, torch.Tensor] = {}
            parent_effects: Dict[str, torch.Tensor] = {}
            for index, name in enumerate(CONSEQUENCE_NAMES):
                without = features.clone()
                without[..., index] = 0.0
                parent_counterfactual, _ = self._evaluate(
                    base_score,
                    score_context,
                    robot_resources,
                    without,
                    parent_reliability,
                    None,
                    decision_mask if mask_aware else None,
                )
                parent_counterfactuals[name] = parent_counterfactual
                parent_effects[name] = parent_score - parent_counterfactual
            reliability = self._assignment_boundary_reliabilities(
                parent_score,
                robot_resources,
                parent_counterfactuals,
                parent_effects,
                decision_mask if mask_aware else None,
            )
            corrections = {
                name: (
                    reliability[:, 0, CONSEQUENCE_NAMES.index(name)] - 1.0
                ).unsqueeze(1)
                * parent_effects[name]
                for name in TARGETED_GLOBAL_CALIBRATION_NAMES
            }
            score = parent_score
            for name in TARGETED_GLOBAL_CALIBRATION_NAMES:
                score = score + corrections[name]
            residual = score - base_score
            score_without_all_consequences, _ = self._evaluate(
                base_score,
                score_context,
                robot_resources,
                torch.zeros_like(features),
                parent_reliability,
                None,
                decision_mask if mask_aware else None,
            )
            counterfactuals = {}
            effects = {}
            for name in CONSEQUENCE_NAMES:
                counterfactual = parent_counterfactuals[name]
                for calibrated_name in TARGETED_GLOBAL_CALIBRATION_NAMES:
                    if calibrated_name != name:
                        counterfactual = (
                            counterfactual + corrections[calibrated_name]
                        )
                counterfactuals[name] = counterfactual
                effects[name] = score - counterfactual
            targeted_global_scales = None
        else:
            if self.architecture in STABLE_LEVERAGE_CALIBRATION_ARCHITECTURES:
                reliability = self._stable_leverage_reliabilities(
                    base_score,
                    robot_resources,
                    features,
                )
            elif self.architecture in {
                "reliability_sparse_monotonic_v7",
                "deconfounded_targeted_reliability_v10",
            }:
                reliability = self._sparse_reliabilities(
                    base_score,
                    score_context,
                    robot_resources,
                    features,
                )
            else:
                reliability = None
            targeted_global_scales = (
                self.targeted_global_calibration()
                if self.targeted_global_calibration is not None
                else None
            )
            score, residual = self._evaluate(
                base_score,
                score_context,
                robot_resources,
                features,
                reliability,
                targeted_global_scales,
                None,
            )
            score_without_all_consequences, _ = self._evaluate(
                base_score,
                score_context,
                robot_resources,
                torch.zeros_like(features),
                reliability,
                targeted_global_scales,
                None,
            )
            counterfactuals = {}
            effects = {}
            for index, name in enumerate(CONSEQUENCE_NAMES):
                without = features.clone()
                without[..., index] = 0.0
                counterfactual, _ = self._evaluate(
                    base_score,
                    score_context,
                    robot_resources,
                    without,
                    reliability,
                    targeted_global_scales,
                    None,
                )
                counterfactuals[name] = counterfactual
                effects[name] = score - counterfactual
        return {
            "schema": AUDIT_SCHEMA,
            "contract": self.contract(),
            "decomposition_mode": (
                "additive"
                if self.architecture
                in {
                    INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE,
                    INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE,
                    CENTERED_BOUNDARY_LINEAR_ARCHITECTURE,
                }
                else "direct_leave_one_feature_out_recompute"
            ),
            "score": score,
            "base_score": base_score,
            "outcome_order": CONSEQUENCE_NAMES,
            "consequence_order": CONSEQUENCE_NAMES,
            "detach_outcomes": should_detach,
            "raw_outcomes": raw,
            "outcomes_for_score": outcomes_for_score,
            "bounded_outcomes": bounded,
            "conditioned_consequence_features": features,
            # Independent architectures expose their literal additive terms
            # separately from full-minus-counterfactual effects.  The two are
            # mathematically equal but may differ by a few float32 ulps.  This
            # lets arbitrary plug-out subsets replay the model's exact ordered
            # additions while LOO training keeps the exact causal effect.
            "additive_contributions": (
                {}
                if additive_contributions is None
                else additive_contributions
            ),
            "reliability_by_head": (
                {}
                if reliability is None
                else {
                    name: reliability[:, 0, index]
                    for index, name in enumerate(CONSEQUENCE_NAMES)
                }
            ),
            "pre_common_reliability_by_head": {
                name: values["pre_common_scale"]
                for name, values in decision_common_mode_diagnostics.items()
            },
            "pre_common_additive_contributions": (
                pre_common_additive_contributions
            ),
            "decision_common_mode_multiplier_by_head": {
                name: values["multiplier"]
                for name, values in decision_common_mode_diagnostics.items()
                if values["logits"].numel() > 0
            },
            "decision_common_mode_logits_by_head": {
                name: values["logits"]
                for name, values in decision_common_mode_diagnostics.items()
                if values["logits"].numel() > 1
            },
            "targeted_global_calibration_scales": (
                {}
                if targeted_global_scales is None
                else dict(targeted_global_scales)
            ),
            "sign_by_outcome": dict(CONSEQUENCE_SIGNS),
            "conditioned_score_residual": residual,
            "counterfactual_scores_without_outcome": counterfactuals,
            "counterfactual_score_without_all_consequences": (
                score_without_all_consequences
            ),
            # Generic training/audit name: this is the exact full-minus-no-head
            # effect, not an additive decomposition assumption.
            "signed_contributions": effects,
            "reconstructed_score": score,
            "reconstruction_error": torch.zeros_like(score),
            "target_switching_available": switch_available,
            "decision_valid_mask": decision_mask,
        }


__all__ = [
    "ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE",
    "AUDIT_SCHEMA",
    "CALIBRATION_SCALE_GRID",
    "STABLE_LEVERAGE_CALIBRATION_ARCHITECTURE",
    "STABLE_LEVERAGE_CALIBRATION_ARCHITECTURES",
    "STABLE_LEVERAGE_MLP_CALIBRATION_ARCHITECTURE",
    "MASKED_ASSIGNMENT_BOUNDARY_MLP_CALIBRATION_ARCHITECTURE",
    "INDEPENDENT_MASKED_MONOTONIC_ARCHITECTURE",
    "INDEPENDENT_BOUNDARY_LINEAR_ARCHITECTURE",
    "CENTERED_BOUNDARY_LINEAR_ARCHITECTURE",
    "TARGETED_GLOBAL_CALIBRATION_ARCHITECTURE",
    "TARGETED_GLOBAL_CALIBRATION_NAMES",
    "AssignmentBoundaryConsequenceCalibration",
    "ConsequenceConditionedScoreHead",
    "consequence_conditioned_score_head_kwargs",
    "CenteredBoundaryConsequenceCalibration",
    "IndependentBoundaryConsequenceCalibration",
    "PositiveGlobalConsequenceCalibration",
    "StableLeverageConsequenceCalibration",
]
