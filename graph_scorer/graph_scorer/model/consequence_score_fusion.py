"""Model-integrated score fusion over four physical consequence heads.

The standalone consequence reranker remains available for historical V100
reproduction.  New deployments use this module inside ``CollaborativeScorer``
so the public model score consumed by Hungarian already contains the learned,
auditable consequence contribution.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn


CONSEQUENCE_NAMES = (
    "coverage_gain",
    "travel_cost",
    "communication_risk",
    "target_switching_risk",
)

CONSEQUENCE_SIGNS = {
    "coverage_gain": 1.0,
    "travel_cost": -1.0,
    "communication_risk": -1.0,
    "target_switching_risk": -1.0,
}

CONSEQUENCE_TRANSFORMS = {
    "coverage_gain": "positive_tanh",
    "travel_cost": "positive_tanh",
    "communication_risk": "probability_identity",
    "target_switching_risk": "probability_identity",
}

DEFAULT_CONSEQUENCE_SCALES = {
    "coverage_gain": 1.0,
    "travel_cost": 5.0,
    "communication_risk": 1.0,
    "target_switching_risk": 1.0,
}

DEFAULT_MAX_WEIGHTS = {name: 1.0 for name in CONSEQUENCE_NAMES}
RESOURCE_DIM = 5
AUDIT_SCHEMA = "consequence_score_fusion.v1"


def _logit(value: float) -> float:
    return math.log(value) - math.log1p(-value)


class ConsequenceScoreFusion(nn.Module):
    """Return ``base + gain - travel - comm - switching`` inside the model.

    Physical predictions are detached by default.  Score supervision can
    therefore learn bounded resource-conditioned gates without corrupting the
    separately supervised physical heads.  Fixed scales preserve physical
    meaning and every named additive contribution supports exact leave-one-out
    intervention.
    """

    def __init__(
        self,
        *,
        scales: Optional[Mapping[str, float]] = None,
        max_weights: Optional[Mapping[str, float]] = None,
        detach_consequences: bool = True,
        initial_gate_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        resolved_scales = dict(
            DEFAULT_CONSEQUENCE_SCALES if scales is None else scales
        )
        resolved_max_weights = dict(
            DEFAULT_MAX_WEIGHTS if max_weights is None else max_weights
        )
        if set(resolved_scales) != set(CONSEQUENCE_NAMES):
            raise ValueError(
                "scales must contain exactly " + ", ".join(CONSEQUENCE_NAMES)
            )
        if set(resolved_max_weights) != set(CONSEQUENCE_NAMES):
            raise ValueError(
                "max_weights must contain exactly "
                + ", ".join(CONSEQUENCE_NAMES)
            )
        scale_values = []
        max_weight_values = []
        for name in CONSEQUENCE_NAMES:
            scale = float(resolved_scales[name])
            maximum = float(resolved_max_weights[name])
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"scale for {name!r} must be finite and positive")
            if not math.isfinite(maximum) or maximum <= 0.0:
                raise ValueError(
                    f"max weight for {name!r} must be finite and positive"
                )
            scale_values.append(scale)
            max_weight_values.append(maximum)
        initial = float(initial_gate_fraction)
        if not math.isfinite(initial) or not 0.0 < initial < 1.0:
            raise ValueError("initial_gate_fraction must be finite and in (0,1)")

        self.detach_consequences = bool(detach_consequences)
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
        self.register_buffer(
            "fixed_max_weights",
            torch.tensor(max_weight_values, dtype=torch.float32),
        )
        self.resource_gate = nn.Linear(RESOURCE_DIM, len(CONSEQUENCE_NAMES))
        nn.init.zeros_(self.resource_gate.weight)
        nn.init.constant_(self.resource_gate.bias, _logit(initial))

    @property
    def scales(self) -> Dict[str, float]:
        values = self.fixed_consequence_scales.detach().cpu().tolist()
        return {
            name: float(values[index])
            for index, name in enumerate(CONSEQUENCE_NAMES)
        }

    @property
    def max_weights(self) -> Dict[str, float]:
        values = self.fixed_max_weights.detach().cpu().tolist()
        return {
            name: float(values[index])
            for index, name in enumerate(CONSEQUENCE_NAMES)
        }

    def contract(self) -> Dict[str, Any]:
        return {
            "schema": AUDIT_SCHEMA,
            "consequence_names": list(CONSEQUENCE_NAMES),
            "consequence_signs": dict(CONSEQUENCE_SIGNS),
            "transform_by_consequence": dict(CONSEQUENCE_TRANSFORMS),
            "fixed_scales": self.scales,
            "max_weights": self.max_weights,
            "detach_consequences": bool(self.detach_consequences),
            "fusion_location": "inside_collaborative_scorer_before_hungarian",
            "model_external_rerank_required": False,
            "resource_only_gate": {
                "input": "robot_resources",
                "resource_dim": RESOURCE_DIM,
                "candidate_invariant": True,
                "pair_inputs": False,
                "parameterization": "max_weight * sigmoid(logit)",
                "nonnegative": True,
                "bounded": True,
            },
            "score_equation": (
                "base+coverage_gain-travel_cost-communication_risk-"
                "target_switching_risk"
            ),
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

    def forward(
        self,
        base_score: torch.Tensor,
        robot_resources: torch.Tensor,
        *,
        coverage_gain: torch.Tensor,
        travel_cost: torch.Tensor,
        communication_risk: torch.Tensor,
        target_switching_risk: torch.Tensor,
        target_switching_available: Optional[torch.Tensor] = None,
        detach_consequences: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if not isinstance(base_score, torch.Tensor) or base_score.dim() != 2:
            raise ValueError("base_score must be a floating [N,M] tensor")
        if not torch.is_floating_point(base_score) or not bool(
            torch.isfinite(base_score).all()
        ):
            raise ValueError("base_score must be finite floating point")
        expected_resources = (base_score.shape[0], RESOURCE_DIM)
        if not isinstance(robot_resources, torch.Tensor) or tuple(
            robot_resources.shape
        ) != expected_resources:
            raise ValueError(
                "robot_resources must have shape " + str(expected_resources)
            )
        if not torch.is_floating_point(robot_resources) or not bool(
            torch.isfinite(robot_resources).all()
        ):
            raise ValueError("robot_resources must be finite floating point")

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

        should_detach = (
            self.detach_consequences
            if detach_consequences is None
            else bool(detach_consequences)
        )
        resources = robot_resources.to(
            device=base_score.device, dtype=base_score.dtype
        )
        maximums = self.fixed_max_weights.to(
            device=base_score.device, dtype=base_score.dtype
        )
        gate_fraction = torch.sigmoid(self.resource_gate(resources))
        gate_by_robot = maximums * gate_fraction
        gate_by_pair = gate_by_robot.unsqueeze(1).expand(
            base_score.shape[0], base_score.shape[1], len(CONSEQUENCE_NAMES)
        )
        scales = self.fixed_consequence_scales.to(
            device=base_score.device, dtype=base_score.dtype
        )
        signs = self.consequence_signs.to(
            device=base_score.device, dtype=base_score.dtype
        )

        bounded: Dict[str, torch.Tensor] = {}
        signed: Dict[str, torch.Tensor] = {}
        outcomes_for_score: Dict[str, torch.Tensor] = {}
        for index, name in enumerate(CONSEQUENCE_NAMES):
            value = raw[name].to(device=base_score.device, dtype=base_score.dtype)
            if name == "target_switching_risk":
                value = torch.where(
                    switch_available,
                    value,
                    torch.zeros_like(value),
                )
            if should_detach:
                value = value.detach()
            outcomes_for_score[name] = value
            if CONSEQUENCE_TRANSFORMS[name] == "probability_identity":
                magnitude = value.clamp(0.0, 1.0)
            else:
                magnitude = torch.tanh(value.clamp_min(0.0) / scales[index])
            bounded[name] = magnitude
            signed[name] = (
                signs[index] * gate_by_pair[..., index] * magnitude
            )
        contribution_sum = sum(
            (signed[name] for name in CONSEQUENCE_NAMES),
            torch.zeros_like(base_score),
        )
        score = base_score + contribution_sum
        return {
            "schema": AUDIT_SCHEMA,
            "contract": self.contract(),
            "score": score,
            "base_score": base_score,
            # Reuse the generic training/intervention interface.
            "outcome_order": CONSEQUENCE_NAMES,
            "consequence_order": CONSEQUENCE_NAMES,
            "detach_outcomes": should_detach,
            "raw_outcomes": raw,
            "outcomes_for_score": outcomes_for_score,
            "bounded_outcomes": bounded,
            "sign_by_outcome": dict(CONSEQUENCE_SIGNS),
            "gate_fractions_by_robot": gate_fraction,
            "gate_by_robot": gate_by_robot,
            "gate_by_pair": gate_by_pair,
            "signed_contributions": signed,
            "contribution_sum": contribution_sum,
            "reconstructed_score": base_score + contribution_sum,
            "reconstruction_error": score - (base_score + contribution_sum),
            "target_switching_available": switch_available,
        }


__all__ = [
    "AUDIT_SCHEMA",
    "CONSEQUENCE_NAMES",
    "CONSEQUENCE_SIGNS",
    "CONSEQUENCE_TRANSFORMS",
    "DEFAULT_CONSEQUENCE_SCALES",
    "DEFAULT_MAX_WEIGHTS",
    "RESOURCE_DIM",
    "ConsequenceScoreFusion",
]
