"""Auditable score decomposition over five physical outcome predictions.

This module is deliberately independent from :mod:`graph_scorer.model.scorer`.
It provides a small, explicit contract for experiments that need to prove that
each predicted consequence can causally affect the Hungarian assignment while
keeping the consequence heads outside the public-score gradient path by
default.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn


OUTCOME_NAMES = (
    "opportunity",
    "reachability",
    "detour",
    "travel",
    "comm",
)

OUTCOME_SIGNS = {
    "opportunity": 1.0,
    "reachability": 1.0,
    "detour": -1.0,
    "travel": -1.0,
    "comm": -1.0,
}

DEFAULT_OUTCOME_SCALES = {
    "opportunity": 1.0,
    "reachability": 1.0,
    "detour": 1.0,
    "travel": 5.0,
    "comm": 1.0,
}

DEFAULT_MAX_WEIGHTS = {
    "opportunity": 1.0,
    "reachability": 1.0,
    "detour": 1.0,
    "travel": 1.0,
    "comm": 1.0,
}

OUTCOME_TRANSFORMS = {
    "opportunity": "positive_tanh",
    "reachability": "probability_identity",
    "detour": "positive_tanh",
    "travel": "positive_tanh",
    "comm": "probability_identity",
}

RESOURCE_DIM = 5
AUDIT_SCHEMA = "outcome_decomposed_score.v1"


def _logit(value: float) -> float:
    return math.log(value) - math.log1p(-value)


class OutcomeDecomposedScore(nn.Module):
    """Build ``base + opportunity + reachability - costs`` explicitly.

    The five physical predictions have shape ``[N, M]``.  Each is converted to
    a bounded, monotonic magnitude using ``tanh(clamp_min(x, 0) / scale)``.
    Scales are fixed buffers, never learned parameters.  One non-negative gate
    per outcome is computed solely from each robot's five resource values and
    then broadcast unchanged over that robot's candidates.  Every gate is
    bounded as ``max_weight * sigmoid(logit)`` so the compositor cannot
    become a new unbounded hidden ScoreHead.

    Args:
        scales: Optional positive fixed scale for every named outcome.  When
            supplied, it must contain exactly the five keys in
            :data:`OUTCOME_NAMES`.
        detach_outcomes: Detach all five outcome predictions from the score
            graph by default.  This lets public-score supervision train the
            resource gate without silently training the physical heads.
        max_weights: Fixed positive upper bound for every outcome gate.
        initial_gate_fraction: Initial fraction of every fixed gate bound.

    ``forward`` returns one complete audit dictionary.  The deployment score
    is available under ``audit["score"]``.
    """

    def __init__(
        self,
        *,
        scales: Optional[Mapping[str, float]] = None,
        max_weights: Optional[Mapping[str, float]] = None,
        detach_outcomes: bool = True,
        initial_gate_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        resolved_scales = dict(DEFAULT_OUTCOME_SCALES if scales is None else scales)
        if set(resolved_scales) != set(OUTCOME_NAMES):
            raise ValueError(
                "scales must contain exactly " + ", ".join(OUTCOME_NAMES)
            )
        scale_values = []
        for name in OUTCOME_NAMES:
            value = float(resolved_scales[name])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"scale for {name!r} must be finite and positive")
            scale_values.append(value)
        resolved_max_weights = dict(
            DEFAULT_MAX_WEIGHTS if max_weights is None else max_weights
        )
        if set(resolved_max_weights) != set(OUTCOME_NAMES):
            raise ValueError(
                "max_weights must contain exactly " + ", ".join(OUTCOME_NAMES)
            )
        max_weight_values = []
        for name in OUTCOME_NAMES:
            value = float(resolved_max_weights[name])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"max weight for {name!r} must be finite and positive"
                )
            max_weight_values.append(value)
        initial_gate_fraction = float(initial_gate_fraction)
        if (
            not math.isfinite(initial_gate_fraction)
            or initial_gate_fraction <= 0.0
            or initial_gate_fraction >= 1.0
        ):
            raise ValueError("initial_gate_fraction must be finite and in (0,1)")

        self.detach_outcomes = bool(detach_outcomes)
        self.register_buffer(
            "fixed_outcome_scales",
            torch.tensor(scale_values, dtype=torch.float32),
        )
        self.register_buffer(
            "outcome_signs",
            torch.tensor(
                [OUTCOME_SIGNS[name] for name in OUTCOME_NAMES],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "fixed_max_weights",
            torch.tensor(max_weight_values, dtype=torch.float32),
        )

        # A single affine map is intentionally sufficient here: it makes the
        # information boundary obvious and auditable.  No pair/frontier/path
        # tensor can enter the gate because its only input dimension is five.
        self.resource_gate = nn.Linear(RESOURCE_DIM, len(OUTCOME_NAMES))
        nn.init.zeros_(self.resource_gate.weight)
        nn.init.constant_(
            self.resource_gate.bias,
            _logit(initial_gate_fraction),
        )

    @property
    def scales(self) -> Dict[str, float]:
        """Return the fixed physical scales as a plain audit mapping."""

        values = self.fixed_outcome_scales.detach().cpu().tolist()
        return {name: float(values[index]) for index, name in enumerate(OUTCOME_NAMES)}

    @property
    def max_weights(self) -> Dict[str, float]:
        values = self.fixed_max_weights.detach().cpu().tolist()
        return {name: float(values[index]) for index, name in enumerate(OUTCOME_NAMES)}

    def contract(self) -> Dict[str, Any]:
        """Return the immutable deployment and attribution contract."""

        return {
            "schema": AUDIT_SCHEMA,
            # Canonical frozen-contract fields.  The more verbose aliases
            # below are retained for human-readable checkpoint reports.
            "outcome_names": list(OUTCOME_NAMES),
            "outcome_signs": dict(OUTCOME_SIGNS),
            "fixed_scales": self.scales,
            "max_weights": self.max_weights,
            "detach": {"outcomes_by_default": bool(self.detach_outcomes)},
            "resource_only_gate": {
                "input": "robot_resources",
                "resource_dim": RESOURCE_DIM,
                "candidate_invariant": True,
                "pair_inputs": False,
                "parameterization": "max_weight * sigmoid(logit)",
                "nonnegative": True,
                "bounded": True,
            },
            "selection_attribution": "outcome_decomposed_score_before_hungarian",
            "contribution_names": list(OUTCOME_NAMES),
            "sign_by_outcome": dict(OUTCOME_SIGNS),
            "transform_by_outcome": dict(OUTCOME_TRANSFORMS),
            "fixed_scale_by_outcome": self.scales,
            "fixed_max_weight_by_outcome": self.max_weights,
            "detach_outcomes": bool(self.detach_outcomes),
            "gate_parameterization": "max_weight_times_sigmoid",
            "gate_input": "robot_resource_5d_candidate_invariant",
            "score_equation": (
                "base+opportunity+reachability-detour-travel-comm"
            ),
        }

    @staticmethod
    def _validate_pair_tensor(
        name: str,
        value: torch.Tensor,
        expected_shape: torch.Size,
    ) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape {tuple(expected_shape)}, "
                f"got {tuple(value.shape)}"
            )
        if not torch.is_floating_point(value):
            raise TypeError(f"{name} must be floating point")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite")

    def forward(
        self,
        base_score: torch.Tensor,
        robot_resources: torch.Tensor,
        *,
        opportunity: torch.Tensor,
        reachability: torch.Tensor,
        detour: torch.Tensor,
        travel: torch.Tensor,
        comm: torch.Tensor,
        detach_outcomes: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Return an auditable decomposed score for every robot/candidate pair."""

        if not isinstance(base_score, torch.Tensor):
            raise TypeError("base_score must be a torch.Tensor")
        if base_score.dim() != 2:
            raise ValueError("base_score must have shape [N, M]")
        if not torch.is_floating_point(base_score):
            raise TypeError("base_score must be floating point")
        if not bool(torch.isfinite(base_score).all()):
            raise ValueError("base_score must be finite")
        if not isinstance(robot_resources, torch.Tensor):
            raise TypeError("robot_resources must be a torch.Tensor")
        expected_resources = (base_score.shape[0], RESOURCE_DIM)
        if tuple(robot_resources.shape) != expected_resources:
            raise ValueError(
                "robot_resources must have shape "
                f"{expected_resources}, got {tuple(robot_resources.shape)}"
            )
        if not torch.is_floating_point(robot_resources):
            raise TypeError("robot_resources must be floating point")
        if not bool(torch.isfinite(robot_resources).all()):
            raise ValueError("robot_resources must be finite")

        raw_outcomes = {
            "opportunity": opportunity,
            "reachability": reachability,
            "detour": detour,
            "travel": travel,
            "comm": comm,
        }
        for name, value in raw_outcomes.items():
            self._validate_pair_tensor(name, value, base_score.shape)

        should_detach = (
            self.detach_outcomes
            if detach_outcomes is None
            else bool(detach_outcomes)
        )
        resources_for_gate = robot_resources.to(
            device=base_score.device,
            dtype=base_score.dtype,
        )
        max_weights = self.fixed_max_weights.to(
            device=base_score.device,
            dtype=base_score.dtype,
        )
        gate_fractions_by_robot = torch.sigmoid(
            self.resource_gate(resources_for_gate)
        )
        gate_by_robot = max_weights * gate_fractions_by_robot
        gate_by_pair = gate_by_robot.unsqueeze(1).expand(
            base_score.shape[0],
            base_score.shape[1],
            len(OUTCOME_NAMES),
        )

        scales = self.fixed_outcome_scales.to(
            device=base_score.device,
            dtype=base_score.dtype,
        )
        signs = self.outcome_signs.to(
            device=base_score.device,
            dtype=base_score.dtype,
        )

        outcomes_for_score: Dict[str, torch.Tensor] = {}
        bounded_outcomes: Dict[str, torch.Tensor] = {}
        unsigned_contributions: Dict[str, torch.Tensor] = {}
        signed_contributions: Dict[str, torch.Tensor] = {}
        signed_stack = []
        for index, name in enumerate(OUTCOME_NAMES):
            value = raw_outcomes[name].to(
                device=base_score.device,
                dtype=base_score.dtype,
            )
            if should_detach:
                value = value.detach()
            outcomes_for_score[name] = value
            if OUTCOME_TRANSFORMS[name] == "probability_identity":
                bounded = value.clamp(0.0, 1.0)
            else:
                bounded = torch.tanh(
                    torch.clamp_min(value, 0.0) / scales[index]
                )
            unsigned = gate_by_pair[..., index] * bounded
            signed = signs[index] * unsigned
            bounded_outcomes[name] = bounded
            unsigned_contributions[name] = unsigned
            signed_contributions[name] = signed
            signed_stack.append(signed)

        stacked_contributions = torch.stack(signed_stack, dim=-1)
        # Use the named, documented order for the actual reconstruction.  A
        # vectorized reduction may choose a different floating-point summation
        # tree, which would make a bit-exact audit fail despite equal values.
        contribution_sum = sum(
            (signed_contributions[name] for name in OUTCOME_NAMES),
            torch.zeros_like(base_score),
        )
        score = base_score + contribution_sum
        reconstructed_score = base_score + contribution_sum

        return {
            "schema": AUDIT_SCHEMA,
            "contract": self.contract(),
            "score": score,
            "base_score": base_score,
            "outcome_order": OUTCOME_NAMES,
            "detach_outcomes": should_detach,
            "raw_outcomes": raw_outcomes,
            "outcomes_for_score": outcomes_for_score,
            "bounded_outcomes": bounded_outcomes,
            "transform_by_outcome": dict(OUTCOME_TRANSFORMS),
            "fixed_scales": scales,
            "fixed_scale_by_outcome": self.scales,
            "fixed_max_weights": max_weights,
            "fixed_max_weight_by_outcome": self.max_weights,
            "signs": signs,
            "sign_by_outcome": dict(OUTCOME_SIGNS),
            "gate_fractions_by_robot": gate_fractions_by_robot,
            "gate_by_robot": gate_by_robot,
            "gate_by_pair": gate_by_pair,
            "unsigned_contributions": unsigned_contributions,
            "signed_contributions": signed_contributions,
            "stacked_signed_contributions": stacked_contributions,
            "contribution_sum": contribution_sum,
            "reconstructed_score": reconstructed_score,
            "reconstruction_error": score - reconstructed_score,
        }


__all__ = [
    "AUDIT_SCHEMA",
    "DEFAULT_MAX_WEIGHTS",
    "DEFAULT_OUTCOME_SCALES",
    "OUTCOME_NAMES",
    "OUTCOME_SIGNS",
    "OUTCOME_TRANSFORMS",
    "RESOURCE_DIM",
    "OutcomeDecomposedScore",
]
