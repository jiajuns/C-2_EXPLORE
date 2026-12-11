"""Low-capacity, zero-shot transition semantic mass calibration.

The calibrator corrects only the total door/window/stairs probability mass in
the three frozen semantic-affordance roles.  It cannot change spatial support,
role geometry, candidate validity, or transition class identity.  Its shared
five-feature body plus one global and three role biases has exactly nine
trainable parameters and is initialized to the identity transform.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import torch
import torch.nn as nn

from graph_scorer.model.semantic_affordance_token import (
    ONTOLOGY_NAMES,
    ROLE_NAMES,
    build_affordance_role_masks,
)


SCHEMA = "transition_semantic_mass_calibrator.v1"
SEMANTIC_CLASS_COUNT = len(ONTOLOGY_NAMES)
TRANSITION_INDICES: Tuple[int, int, int] = (3, 4, 5)
STRUCTURE_INDICES: Tuple[int, int, int] = (0, 1, 2)
ROOM_OBJECT_INDICES: Tuple[int, ...] = tuple(range(6, 13))
OTHER_INDICES: Tuple[int, int, int] = (13, 14, 15)
CONTEXT_NAMES: Tuple[str, ...] = (
    "transition_mass",
    "structure_mass",
    "room_object_mass",
    "other_mass",
    "entropy_mass",
)


@dataclass
class TransitionMassCalibrationFeatures:
    """Pair-local inputs extracted with the frozen v23 role geometry."""

    role_probability: torch.Tensor
    context: torch.Tensor
    valid_mask: torch.Tensor
    role_masks: torch.Tensor


@dataclass
class TransitionMassCalibrationOutput:
    """Mass-only calibrated role probabilities and hard invariants."""

    raw_role_probability: torch.Tensor
    calibrated_role_probability: torch.Tensor
    raw_transition_mass: torch.Tensor
    calibrated_transition_mass: torch.Tensor
    requested_transition_mass: torch.Tensor
    delta_mass: torch.Tensor
    context: torch.Tensor
    valid_mask: torch.Tensor


def _unit_interval(value: torch.Tensor, *, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    else:
        tensor = tensor.to(torch.float32)
    if not bool(torch.isfinite(tensor).all()) or bool(
        ((tensor < 0.0) | (tensor > 1.0)).any()
    ):
        raise ValueError("%s must be finite in [0,1]" % name)
    return tensor


def _valid_mask(value: Any, *, pair_shape: Tuple[int, int]) -> torch.Tensor:
    raw = torch.as_tensor(value)
    if tuple(raw.shape) == pair_shape + (1,):
        return raw.squeeze(-1).bool()
    if tuple(raw.shape) == pair_shape:
        return raw.bool()
    raise ValueError("patch_valid_mask must have shape [N,M] or [N,M,1]")


def _pool_role_content(
    content: torch.Tensor,
    *,
    visible: torch.Tensor,
    roles: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if content.dim() != 5 or tuple(content.shape[:2]) != tuple(roles.shape[:2]):
        raise ValueError("semantic content does not align with role masks")
    if tuple(content.shape[-2:]) != tuple(roles.shape[-2:]):
        raise ValueError("semantic content spatial shape drifted")
    evidence = content * visible.to(dtype=content.dtype)
    denominator = roles.sum(dim=(-2, -1))
    numerator = torch.einsum(
        "nmchw,nmrhw->nmrc",
        evidence,
        roles.to(device=content.device, dtype=content.dtype),
    )
    pooled = numerator / denominator.unsqueeze(-1).clamp_min(1.0e-12)
    pooled = torch.where(
        denominator.unsqueeze(-1) > 0.0,
        pooled,
        torch.zeros_like(pooled),
    )
    return torch.where(
        valid[:, :, None, None], pooled, torch.zeros_like(pooled)
    )


def extract_transition_mass_calibration_features(
    semantic_patch: Any,
    rgb_availability: Any,
    gain_path_patch: Any,
    patch_valid_mask: Any,
    *,
    patch_resolution_m: float,
) -> TransitionMassCalibrationFeatures:
    """Pool full P16 and five mass-calibration contexts in frozen roles."""

    semantic = _unit_interval(
        torch.as_tensor(semantic_patch), name="semantic_patch"
    )
    if semantic.dim() != 5 or int(semantic.shape[2]) != 17:
        raise ValueError("semantic_patch must have shape [N,M,17,H,W]")
    probability = semantic[:, :, :SEMANTIC_CLASS_COUNT]
    entropy = semantic[:, :, SEMANTIC_CLASS_COUNT : SEMANTIC_CLASS_COUNT + 1]
    visible = _unit_interval(
        torch.as_tensor(rgb_availability), name="rgb_availability"
    ).to(device=probability.device)
    expected_visible = (
        int(probability.shape[0]),
        int(probability.shape[1]),
        1,
        int(probability.shape[-2]),
        int(probability.shape[-1]),
    )
    if tuple(visible.shape) != expected_visible:
        raise ValueError("rgb_availability must have shape [N,M,1,H,W]")
    valid = _valid_mask(
        patch_valid_mask,
        pair_shape=(int(probability.shape[0]), int(probability.shape[1])),
    ).to(device=probability.device)
    roles = build_affordance_role_masks(
        gain_path_patch, patch_resolution_m=float(patch_resolution_m)
    ).to(device=probability.device)
    role_probability = _pool_role_content(
        probability, visible=visible, roles=roles, valid=valid
    )
    group_content = torch.cat(
        (
            probability[:, :, list(TRANSITION_INDICES)].sum(
                dim=2, keepdim=True
            ),
            probability[:, :, list(STRUCTURE_INDICES)].sum(
                dim=2, keepdim=True
            ),
            probability[:, :, list(ROOM_OBJECT_INDICES)].sum(
                dim=2, keepdim=True
            ),
            probability[:, :, list(OTHER_INDICES)].sum(dim=2, keepdim=True),
            entropy,
        ),
        dim=2,
    )
    context = _pool_role_content(
        group_content, visible=visible, roles=roles, valid=valid
    )
    raw_transition = role_probability[..., list(TRANSITION_INDICES)].sum(
        dim=-1
    )
    if not torch.allclose(
        context[..., 0], raw_transition, rtol=1.0e-6, atol=1.0e-7
    ):
        raise RuntimeError("transition context and role probabilities differ")
    roles = torch.where(
        valid[:, :, None, None, None], roles, torch.zeros_like(roles)
    )
    return TransitionMassCalibrationFeatures(
        role_probability=role_probability,
        context=context,
        valid_mask=valid,
        role_masks=roles,
    )


class TransitionSemanticMassCalibrator(nn.Module):
    """Nine-parameter role-shared, identity-initialized mass calibrator."""

    schema = SCHEMA

    def __init__(
        self,
        *,
        mass_delta_bound: float = 0.10,
        presence_threshold: float = 0.01,
    ) -> None:
        super().__init__()
        bound = float(mass_delta_bound)
        if not torch.isfinite(torch.tensor(bound)) or bound <= 0.0 or bound > 1.0:
            raise ValueError("mass_delta_bound must lie in (0,1]")
        threshold = float(presence_threshold)
        if (
            not torch.isfinite(torch.tensor(threshold))
            or threshold <= 0.0
            or threshold >= 1.0
        ):
            raise ValueError("presence_threshold must lie in (0,1)")
        self.mass_delta_bound = bound
        self.presence_threshold = threshold
        self.context_weight = nn.Parameter(torch.zeros(len(CONTEXT_NAMES)))
        self.bias = nn.Parameter(torch.zeros(()))
        self.role_bias = nn.Parameter(torch.zeros(len(ROLE_NAMES)))

    @property
    def parameter_count(self) -> int:
        return sum(int(parameter.numel()) for parameter in self.parameters())

    def forward(
        self,
        role_probability: torch.Tensor,
        context: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> TransitionMassCalibrationOutput:
        probability = torch.as_tensor(role_probability).detach().to(
            device=self.context_weight.device,
            dtype=self.context_weight.dtype,
        )
        context_value = torch.as_tensor(context).detach().to(
            device=probability.device,
            dtype=probability.dtype,
        )
        valid = torch.as_tensor(
            valid_mask, device=probability.device, dtype=torch.bool
        )
        if probability.dim() != 4 or tuple(probability.shape[-2:]) != (
            len(ROLE_NAMES),
            SEMANTIC_CLASS_COUNT,
        ):
            raise ValueError("role_probability must have shape [B,K,3,16]")
        if tuple(context_value.shape) != tuple(probability.shape[:-1]) + (
            len(CONTEXT_NAMES),
        ):
            raise ValueError("mass calibration context must have shape [B,K,3,5]")
        if tuple(valid.shape) != tuple(probability.shape[:2]):
            raise ValueError("valid_mask must have shape [B,K]")
        if not bool(torch.isfinite(probability).all()) or bool(
            ((probability < 0.0) | (probability > 1.0)).any()
        ):
            raise ValueError("role_probability must be finite in [0,1]")
        if not bool(torch.isfinite(context_value).all()) or bool(
            ((context_value < 0.0) | (context_value > 1.0)).any()
        ):
            raise ValueError("mass calibration context must be finite in [0,1]")

        raw_transition_probability = probability[..., list(TRANSITION_INDICES)]
        raw_transition_mass = raw_transition_probability.sum(dim=-1)
        total_mass = probability.sum(dim=-1).clamp(0.0, 1.0)
        raw_nontransition_mass = (total_mass - raw_transition_mass).clamp_min(0.0)
        linear = torch.einsum(
            "...rf,f->...r", context_value, self.context_weight
        )
        linear = linear + self.bias + self.role_bias
        delta = self.mass_delta_bound * torch.tanh(linear)
        requested = (raw_transition_mass + delta).clamp_min(0.0)
        requested = torch.minimum(requested, total_mass)
        # Preserve the raw per-class presence pattern while keeping the
        # transition conditional exactly fixed.  Because every transition
        # class is scaled by calibrated_mass/raw_mass, each raw-positive class
        # induces a lower bound on mass and each raw-negative nonzero class an
        # upper bound.  This is a deployment-time invariant, not a loss term.
        threshold = torch.as_tensor(
            self.presence_threshold,
            device=probability.device,
            dtype=probability.dtype,
        )
        positive = raw_transition_probability >= threshold
        nonzero_negative = (raw_transition_probability > 0.0) & ~positive
        lower_candidates = raw_transition_mass.unsqueeze(-1) * (
            threshold * (1.0 + 1.0e-6)
        ) / raw_transition_probability.clamp_min(1.0e-12)
        lower_candidates = torch.minimum(
            lower_candidates, raw_transition_mass.unsqueeze(-1)
        )
        lower_candidates = torch.where(
            positive, lower_candidates, torch.zeros_like(lower_candidates)
        )
        presence_lower = lower_candidates.amax(dim=-1)
        upper_candidates = raw_transition_mass.unsqueeze(-1) * (
            threshold * (1.0 - 1.0e-6)
        ) / raw_transition_probability.clamp_min(1.0e-12)
        upper_candidates = torch.maximum(
            upper_candidates, raw_transition_mass.unsqueeze(-1)
        )
        upper_candidates = torch.where(
            nonzero_negative,
            upper_candidates,
            total_mass.unsqueeze(-1).expand_as(upper_candidates),
        )
        presence_upper = upper_candidates.amin(dim=-1)
        requested = torch.maximum(requested, presence_lower)
        requested = torch.minimum(requested, presence_upper)
        requested = torch.where(
            raw_transition_mass > 1.0e-12,
            requested,
            raw_transition_mass,
        )
        # If no non-transition mass exists, reducing transition mass would
        # require inventing a class identity.  Keep the raw mass instead.
        calibrated_mass = torch.where(
            (raw_nontransition_mass <= 1.0e-12) & (requested < raw_transition_mass),
            raw_transition_mass,
            requested,
        )

        transition_conditional = raw_transition_probability / (
            raw_transition_mass.unsqueeze(-1).clamp_min(1.0e-12)
        )
        uniform = torch.full_like(transition_conditional, 1.0 / 3.0)
        transition_conditional = torch.where(
            raw_transition_mass.unsqueeze(-1) > 1.0e-12,
            transition_conditional,
            uniform,
        )
        calibrated_transition = transition_conditional * calibrated_mass.unsqueeze(-1)

        nontransition_mask = torch.ones(
            SEMANTIC_CLASS_COUNT,
            dtype=torch.bool,
            device=probability.device,
        )
        nontransition_mask[list(TRANSITION_INDICES)] = False
        raw_nontransition = probability[..., nontransition_mask]
        desired_nontransition_mass = (total_mass - calibrated_mass).clamp_min(0.0)
        scale = desired_nontransition_mass / raw_nontransition_mass.clamp_min(1.0e-12)
        calibrated_nontransition = raw_nontransition * scale.unsqueeze(-1)
        calibrated = torch.zeros_like(probability)
        calibrated[..., list(TRANSITION_INDICES)] = calibrated_transition
        calibrated[..., nontransition_mask] = calibrated_nontransition

        # Zero initialization is a public safety contract: its forward value
        # must be bit-exact raw, while gradients must still reach all nine
        # parameters on the first optimization step.  The straight-through
        # zero below provides the recomposition gradient with an exact-zero
        # forward value.
        exact_identity = delta == 0.0
        calibrated = torch.where(
            exact_identity.unsqueeze(-1),
            probability + (calibrated - calibrated.detach()),
            calibrated,
        )
        calibrated_mass = torch.where(
            exact_identity,
            raw_transition_mass
            + (calibrated_mass - calibrated_mass.detach()),
            calibrated_mass,
        )

        pair_gate = valid[:, :, None]
        calibrated = torch.where(
            pair_gate.unsqueeze(-1), calibrated, torch.zeros_like(calibrated)
        )
        raw = torch.where(
            pair_gate.unsqueeze(-1), probability, torch.zeros_like(probability)
        )
        calibrated_mass = torch.where(
            pair_gate, calibrated_mass, torch.zeros_like(calibrated_mass)
        )
        raw_transition_mass = torch.where(
            pair_gate, raw_transition_mass, torch.zeros_like(raw_transition_mass)
        )
        requested = torch.where(pair_gate, requested, torch.zeros_like(requested))
        delta = torch.where(pair_gate, delta, torch.zeros_like(delta))
        if not torch.allclose(
            calibrated.sum(dim=-1), raw.sum(dim=-1), rtol=1.0e-5, atol=1.0e-6
        ):
            raise RuntimeError("mass calibration did not conserve probability")
        return TransitionMassCalibrationOutput(
            raw_role_probability=raw,
            calibrated_role_probability=calibrated,
            raw_transition_mass=raw_transition_mass,
            calibrated_transition_mass=calibrated_mass,
            requested_transition_mass=requested,
            delta_mass=delta,
            context=context_value,
            valid_mask=valid,
        )


__all__ = [
    "CONTEXT_NAMES",
    "OTHER_INDICES",
    "ROOM_OBJECT_INDICES",
    "SCHEMA",
    "STRUCTURE_INDICES",
    "TRANSITION_INDICES",
    "TransitionMassCalibrationFeatures",
    "TransitionMassCalibrationOutput",
    "TransitionSemanticMassCalibrator",
    "extract_transition_mass_calibration_features",
]
