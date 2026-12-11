"""Low-capacity calibration for decision-local semantic class identity.

The calibrator deliberately does not rewrite the global semantic belief.  It
only redistributes the existing door/window/stairs probability mass inside
the three frozen decision roles used by the Path-AUC audit.  Consequently the
semantic support, total transition mass, and all thirteen non-transition
classes remain unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


SEMANTIC_CLASS_COUNT = 16
CALIBRATOR_CHECKPOINT_SCHEMA = "role_local_transition_identity_checkpoint.v1"
TRANSITION_ONLY_CONTEXT = "transition_only"
ROLE_LOCAL_FULL_CONTEXT = "role_local_full_context"
TRANSITION_INDICES: Tuple[int, int, int] = (3, 4, 5)
ROLE_CHANNELS: Tuple[Tuple[str, int, int], ...] = (
    ("path_neighborhood", 5, 5),
    ("frontier_neighborhood", 8, 7),
    ("beyond_frontier_neighborhood", 3, 5),
)


@dataclass
class RoleSemanticCalibrationOutput:
    """Decision-local semantic features and calibration invariants."""

    raw_features: torch.Tensor
    calibrated_features: torch.Tensor
    role_support: torch.Tensor
    valid_mask: torch.Tensor
    transition_mass_error: torch.Tensor
    logit_delta: torch.Tensor


@dataclass
class RoleLocalSemanticRankOutput:
    """Bounded scalar residual produced by the exact 3x16 rank head."""

    features: torch.Tensor
    raw_residual: torch.Tensor
    effective_residual: torch.Tensor
    valid_mask: torch.Tensor


def _require_finite_unit_interval(value: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError("%s must be finite" % name)
    if bool(((value < 0.0) | (value > 1.0)).any()):
        raise ValueError("%s must lie in [0,1]" % name)


def build_role_local_semantic_masks(gain_path_patch: torch.Tensor) -> torch.Tensor:
    """Build the exact path/frontier/beyond masks used by the P16 token."""

    gain = torch.as_tensor(gain_path_patch)
    if gain.dim() != 5:
        raise ValueError("gain_path_patch must have shape [N,M,C,H,W]")
    required_channel_count = max(channel for _, channel, _ in ROLE_CHANNELS) + 1
    if int(gain.shape[2]) < required_channel_count:
        raise ValueError("gain_path_patch lacks a frozen role channel")
    if not gain.is_floating_point():
        gain = gain.float()
    _require_finite_unit_interval(gain, "gain_path_patch")
    masks = []
    for _, channel, kernel in ROLE_CHANNELS:
        role_mask = gain[:, :, channel : channel + 1]
        if kernel > 1:
            shape = role_mask.shape
            role_mask = F.max_pool2d(
                role_mask.reshape(-1, 1, shape[-2], shape[-1]),
                kernel_size=kernel,
                stride=1,
                padding=kernel // 2,
            ).reshape(shape)
        masks.append(role_mask)
    return torch.cat(masks, dim=2)


def extract_role_local_semantic_features(
    semantic_patch: torch.Tensor,
    semantic_availability: torch.Tensor,
    semantic_confidence: torch.Tensor,
    gain_path_patch: torch.Tensor,
    patch_valid_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the frozen ``path/frontier/beyond x 16`` feature contract.

    ``gain_path_patch`` is required to be normalized to ``[0,1]``.  The
    function is intentionally strict because a silent uint8/float mismatch
    would change the effective spatial support by 255x.
    """

    semantic_patch = torch.as_tensor(semantic_patch)
    semantic_availability = torch.as_tensor(semantic_availability)
    semantic_confidence = torch.as_tensor(semantic_confidence)
    gain_path_patch = torch.as_tensor(gain_path_patch)
    patch_valid_mask = torch.as_tensor(patch_valid_mask)

    if semantic_patch.dim() != 5:
        raise ValueError("semantic_patch must have shape [N,M,C,H,W]")
    if int(semantic_patch.shape[2]) != SEMANTIC_CLASS_COUNT + 1:
        raise ValueError("semantic_patch must contain P16 plus entropy")
    expected_support_shape = (
        int(semantic_patch.shape[0]),
        int(semantic_patch.shape[1]),
        1,
        int(semantic_patch.shape[3]),
        int(semantic_patch.shape[4]),
    )
    if tuple(semantic_availability.shape) != expected_support_shape:
        raise ValueError("semantic_availability does not align with semantic_patch")
    if tuple(semantic_confidence.shape) != expected_support_shape:
        raise ValueError("semantic_confidence does not align with semantic_patch")
    if gain_path_patch.dim() != 5:
        raise ValueError("gain_path_patch must have shape [N,M,C,H,W]")
    if tuple(gain_path_patch.shape[:2]) != tuple(semantic_patch.shape[:2]) or tuple(
        gain_path_patch.shape[-2:]
    ) != tuple(semantic_patch.shape[-2:]):
        raise ValueError("gain_path_patch does not align with semantic_patch")
    required_channel_count = max(channel for _, channel, _ in ROLE_CHANNELS) + 1
    if int(gain_path_patch.shape[2]) < required_channel_count:
        raise ValueError("gain_path_patch lacks a frozen role channel")

    if tuple(patch_valid_mask.shape) == tuple(semantic_patch.shape[:2]) + (1,):
        valid_mask = patch_valid_mask.squeeze(-1).bool()
    elif tuple(patch_valid_mask.shape) == tuple(semantic_patch.shape[:2]):
        valid_mask = patch_valid_mask.bool()
    else:
        raise ValueError("patch_valid_mask must have shape [N,M] or [N,M,1]")

    probability = semantic_patch[:, :, :SEMANTIC_CLASS_COUNT]
    if not probability.is_floating_point():
        probability = probability.float()
    dtype = probability.dtype
    availability = semantic_availability.to(dtype=dtype)
    confidence = semantic_confidence.to(dtype=dtype)
    gain = gain_path_patch.to(dtype=dtype)
    _require_finite_unit_interval(probability, "semantic probability")
    _require_finite_unit_interval(availability, "semantic availability")
    _require_finite_unit_interval(confidence, "semantic confidence")
    _require_finite_unit_interval(gain, "gain_path_patch")

    evidence = probability * availability * confidence
    role_masks = build_role_local_semantic_masks(gain)
    feature_blocks = []
    for role_index in range(len(ROLE_CHANNELS)):
        role_mask = role_masks[:, :, role_index : role_index + 1]
        denominator = role_mask.sum(dim=(-2, -1))
        features = (evidence * role_mask).sum(dim=(-2, -1))
        features = features / denominator.clamp_min(1.0e-12)
        features = torch.where(
            denominator > 0.0,
            features,
            torch.zeros_like(features),
        )
        feature_blocks.append(features)

    role_features = torch.stack(feature_blocks, dim=2)
    role_features = torch.where(
        valid_mask[:, :, None, None],
        role_features,
        torch.zeros_like(role_features),
    )
    if tuple(role_features.shape[2:]) != (
        len(ROLE_CHANNELS),
        SEMANTIC_CLASS_COUNT,
    ):
        raise RuntimeError("role-local semantic feature layout is not 3x16")
    return role_features, valid_mask


class RoleLocalSemanticRankHead(nn.Module):
    """Exactly 48 weights for a label-only candidate ranking residual.

    The head consumes frozen ``path/frontier/beyond x P16`` evidence.  It has
    no bias and detaches its input, so training cannot rewrite the semantic
    encoder, completion branch, geometry baseline, or public score.  The
    scalar residual is bounded, centered over legal candidates per robot, and
    exact zero for invalid or single-candidate rows.
    """

    schema = "role_local_semantic_rank_head.v1"

    def __init__(self, *, residual_bound: float = 0.5) -> None:
        super().__init__()
        residual_bound = float(residual_bound)
        if not torch.isfinite(torch.tensor(residual_bound)):
            raise ValueError("role-local semantic rank bound must be finite")
        if residual_bound <= 0.0:
            raise ValueError("role-local semantic rank bound must be positive")
        self.residual_bound = residual_bound
        self.weight = nn.Parameter(
            torch.zeros(len(ROLE_CHANNELS), SEMANTIC_CLASS_COUNT)
        )

    @property
    def parameter_count(self) -> int:
        return sum(int(parameter.numel()) for parameter in self.parameters())

    def forward(
        self,
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> RoleLocalSemanticRankOutput:
        features = torch.as_tensor(features).detach().to(
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        valid_mask = torch.as_tensor(
            valid_mask,
            device=features.device,
            dtype=torch.bool,
        )
        if features.dim() != 4 or tuple(features.shape[-2:]) != (
            len(ROLE_CHANNELS),
            SEMANTIC_CLASS_COUNT,
        ):
            raise ValueError(
                "role-local semantic rank features must have shape [N,M,3,16]"
            )
        if tuple(valid_mask.shape) != tuple(features.shape[:2]):
            raise ValueError(
                "role-local semantic rank valid_mask must have shape [N,M]"
            )
        _require_finite_unit_interval(features, "role-local semantic rank features")

        raw_residual = torch.einsum("nmrc,rc->nm", features, self.weight)
        bounded = self.residual_bound * torch.tanh(
            raw_residual / self.residual_bound
        )
        gate = valid_mask.to(dtype=bounded.dtype)
        count = gate.sum(dim=1, keepdim=True).clamp_min(1.0)
        row_mean = (bounded * gate).sum(dim=1, keepdim=True) / count
        effective = (bounded - row_mean) * gate
        maximum = effective.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(
            self.residual_bound
            / maximum.clamp_min(torch.finfo(effective.dtype).tiny),
            max=1.0,
        )
        effective = effective * scale
        return RoleLocalSemanticRankOutput(
            features=features,
            raw_residual=raw_residual,
            effective_residual=effective,
            valid_mask=valid_mask,
        )


class RoleLocalTransitionIdentityCalibrator(nn.Module):
    """Bounded transition identity correction with 15 or 111 parameters.

    The input feature tensor is detached before calibration.  This keeps the
    sidecar from changing the existing semantic encoder or completion branch
    when it is later attached to a scorer.
    """

    schema = "role_local_transition_identity_calibrator.v1"

    def __init__(
        self,
        *,
        max_logit_delta: float = 2.0,
        epsilon: float = 1.0e-8,
        context_mode: str = TRANSITION_ONLY_CONTEXT,
    ) -> None:
        super().__init__()
        if not (float(max_logit_delta) > 0.0):
            raise ValueError("max_logit_delta must be positive")
        if not (float(epsilon) > 0.0):
            raise ValueError("epsilon must be positive")
        if context_mode not in {
            TRANSITION_ONLY_CONTEXT,
            ROLE_LOCAL_FULL_CONTEXT,
        }:
            raise ValueError("unsupported semantic calibration context_mode")
        self.max_logit_delta = float(max_logit_delta)
        self.epsilon = float(epsilon)
        self.context_mode = str(context_mode)
        context_width = (
            3 if self.context_mode == TRANSITION_ONLY_CONTEXT else 35
        )
        self.weight = nn.Parameter(torch.zeros(3, context_width))
        self.bias = nn.Parameter(torch.zeros(3))
        self.role_gate_logit = nn.Parameter(torch.zeros(len(ROLE_CHANNELS)))

    @property
    def parameter_count(self) -> int:
        return sum(int(parameter.numel()) for parameter in self.parameters())

    def build_context(
        self,
        raw_features: torch.Tensor,
        conditional: torch.Tensor,
    ) -> torch.Tensor:
        """Build the frozen input used by the bounded identity correction."""

        log_conditional = torch.log(conditional.clamp_min(self.epsilon))
        centered_log = log_conditional - log_conditional.mean(
            dim=-1, keepdim=True
        )
        if self.context_mode == TRANSITION_ONLY_CONTEXT:
            return centered_log
        support = raw_features.sum(dim=-1, keepdim=True)
        composition = raw_features / support.clamp_min(self.epsilon)
        cross_role_composition = (
            composition.sum(dim=-2, keepdim=True) - composition
        ) / max(len(ROLE_CHANNELS) - 1, 1)
        return torch.cat(
            (centered_log, composition, cross_role_composition), dim=-1
        )

    def calibrate_conditional(
        self,
        conditional: torch.Tensor,
        role_index: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Calibrate flattened transition conditionals for supervision."""

        conditional = torch.as_tensor(conditional, dtype=self.weight.dtype)
        role_index = torch.as_tensor(
            role_index, dtype=torch.long, device=conditional.device
        )
        if conditional.dim() != 2 or int(conditional.shape[-1]) != 3:
            raise ValueError("conditional must have shape [K,3]")
        if tuple(role_index.shape) != tuple(conditional.shape[:-1]):
            raise ValueError("role_index does not align with conditional")
        if bool(((role_index < 0) | (role_index >= len(ROLE_CHANNELS))).any()):
            raise ValueError("role_index lies outside the frozen role set")
        _require_finite_unit_interval(conditional, "transition conditional")
        if context is None:
            if self.context_mode != TRANSITION_ONLY_CONTEXT:
                raise ValueError("full-context calibrator requires context")
            log_conditional = torch.log(conditional.clamp_min(self.epsilon))
            context = log_conditional - log_conditional.mean(
                dim=-1, keepdim=True
            )
        else:
            context = torch.as_tensor(
                context, dtype=self.weight.dtype, device=conditional.device
            )
        if tuple(context.shape) != (
            int(conditional.shape[0]),
            int(self.weight.shape[1]),
        ):
            raise ValueError("semantic calibration context width mismatch")
        if not bool(torch.isfinite(context).all()):
            raise ValueError("semantic calibration context must be finite")
        projected = torch.matmul(context, self.weight.transpose(0, 1))
        projected = projected + self.bias
        gate = torch.sigmoid(self.role_gate_logit[role_index]).unsqueeze(-1)
        logit_delta = self.max_logit_delta * torch.tanh(gate * projected)
        reweighted = conditional * torch.exp(logit_delta)
        calibrated = reweighted / reweighted.sum(
            dim=-1, keepdim=True
        ).clamp_min(self.epsilon)
        return calibrated, logit_delta

    def calibrate_features(
        self,
        raw_features: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        *,
        enabled: bool = True,
    ) -> RoleSemanticCalibrationOutput:
        raw_features = torch.as_tensor(raw_features).detach()
        if raw_features.dim() < 2 or tuple(raw_features.shape[-2:]) != (
            len(ROLE_CHANNELS),
            SEMANTIC_CLASS_COUNT,
        ):
            raise ValueError("raw_features must end in [3,16]")
        if not raw_features.is_floating_point():
            raw_features = raw_features.float()
        _require_finite_unit_interval(raw_features, "raw role features")

        prefix_shape = tuple(raw_features.shape[:-2])
        if valid_mask is None:
            resolved_valid = torch.ones(
                prefix_shape, dtype=torch.bool, device=raw_features.device
            )
        else:
            resolved_valid = torch.as_tensor(
                valid_mask, dtype=torch.bool, device=raw_features.device
            )
            if tuple(resolved_valid.shape) != prefix_shape:
                raise ValueError("valid_mask does not align with raw_features")

        transition_index = torch.as_tensor(
            TRANSITION_INDICES, dtype=torch.long, device=raw_features.device
        )
        transition = raw_features.index_select(-1, transition_index)
        transition_mass = transition.sum(dim=-1, keepdim=True)
        role_support = raw_features.sum(dim=-1, keepdim=True)
        role_support = torch.where(
            resolved_valid[..., None, None],
            role_support,
            torch.zeros_like(role_support),
        )
        if not enabled:
            zeros = torch.zeros_like(transition)
            return RoleSemanticCalibrationOutput(
                raw_features=raw_features,
                calibrated_features=raw_features,
                role_support=role_support,
                valid_mask=resolved_valid,
                transition_mass_error=torch.zeros_like(transition_mass),
                logit_delta=zeros,
            )

        parameter_dtype = self.weight.dtype
        working = transition.to(dtype=parameter_dtype)
        mass = transition_mass.to(dtype=parameter_dtype)
        conditional = working / mass.clamp_min(self.epsilon)
        working_features = raw_features.to(dtype=parameter_dtype)
        context = self.build_context(working_features, conditional)
        flat_conditional = conditional.reshape(-1, 3)
        flat_context = context.reshape(-1, int(self.weight.shape[1]))
        flat_role_index = torch.arange(
            len(ROLE_CHANNELS), device=raw_features.device
        ).reshape((1,) * len(prefix_shape) + (len(ROLE_CHANNELS),))
        flat_role_index = flat_role_index.expand(
            *prefix_shape, len(ROLE_CHANNELS)
        ).reshape(-1)
        flat_calibrated, flat_delta = self.calibrate_conditional(
            flat_conditional,
            flat_role_index,
            flat_context,
        )
        calibrated_conditional = flat_calibrated.reshape_as(conditional)
        logit_delta = flat_delta.reshape_as(conditional)
        calibrated_transition = calibrated_conditional * mass
        calibrated_transition = torch.where(
            mass > self.epsilon,
            calibrated_transition,
            working,
        ).to(dtype=raw_features.dtype)

        calibrated = raw_features.clone()
        calibrated[..., list(TRANSITION_INDICES)] = calibrated_transition
        calibrated = torch.where(
            resolved_valid[..., None, None],
            calibrated,
            torch.zeros_like(calibrated),
        )
        raw_validated = torch.where(
            resolved_valid[..., None, None],
            raw_features,
            torch.zeros_like(raw_features),
        )
        calibrated_mass = calibrated[..., list(TRANSITION_INDICES)].sum(
            dim=-1, keepdim=True
        )
        raw_mass = raw_validated[..., list(TRANSITION_INDICES)].sum(
            dim=-1, keepdim=True
        )
        return RoleSemanticCalibrationOutput(
            raw_features=raw_validated,
            calibrated_features=calibrated,
            role_support=role_support,
            valid_mask=resolved_valid,
            transition_mass_error=(calibrated_mass - raw_mass).abs(),
            logit_delta=logit_delta.to(dtype=raw_features.dtype),
        )

    def forward(
        self,
        semantic_patch: torch.Tensor,
        semantic_availability: torch.Tensor,
        semantic_confidence: torch.Tensor,
        gain_path_patch: torch.Tensor,
        patch_valid_mask: torch.Tensor,
        *,
        enabled: bool = True,
    ) -> RoleSemanticCalibrationOutput:
        raw_features, valid_mask = extract_role_local_semantic_features(
            torch.as_tensor(semantic_patch).detach(),
            torch.as_tensor(semantic_availability).detach(),
            torch.as_tensor(semantic_confidence).detach(),
            torch.as_tensor(gain_path_patch).detach(),
            torch.as_tensor(patch_valid_mask).detach(),
        )
        return self.calibrate_features(
            raw_features, valid_mask, enabled=enabled
        )


def load_role_local_calibrator_checkpoint(
    path: Union[str, Path],
    *,
    expected_ontology_sha256: Optional[str] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[RoleLocalTransitionIdentityCalibrator, Mapping[str, Any]]:
    """Load a frozen calibrator and fail closed on provenance drift."""

    checkpoint_path = Path(path).expanduser().resolve()
    payload = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    if not isinstance(payload, Mapping):
        raise ValueError("semantic calibrator checkpoint must be a mapping")
    if payload.get("schema") != CALIBRATOR_CHECKPOINT_SCHEMA:
        raise ValueError("semantic calibrator checkpoint schema mismatch")
    ontology_sha256 = str(payload.get("ontology_sha256", ""))
    if expected_ontology_sha256 is not None and ontology_sha256 != str(
        expected_ontology_sha256
    ):
        raise ValueError("semantic calibrator ontology SHA-256 mismatch")
    config = payload.get("model_config")
    if not isinstance(config, Mapping):
        raise ValueError("semantic calibrator checkpoint lacks model_config")
    model = RoleLocalTransitionIdentityCalibrator(
        max_logit_delta=float(config.get("max_logit_delta", 0.0)),
        epsilon=float(config.get("epsilon", 0.0)),
        context_mode=str(config.get("context_mode", TRANSITION_ONLY_CONTEXT)),
    )
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("semantic calibrator checkpoint lacks state_dict")
    expected_keys = set(model.state_dict())
    if set(state_dict) != expected_keys:
        raise ValueError("semantic calibrator checkpoint state keys mismatch")
    model.load_state_dict(state_dict, strict=True)
    declared_parameter_count = int(config.get("parameter_count", -1))
    if model.parameter_count != declared_parameter_count:
        raise RuntimeError("semantic calibrator parameter budget drifted")
    if not all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
        raise ValueError("semantic calibrator checkpoint contains non-finite values")
    model.eval()
    return model, payload


__all__ = [
    "CALIBRATOR_CHECKPOINT_SCHEMA",
    "ROLE_LOCAL_FULL_CONTEXT",
    "ROLE_CHANNELS",
    "build_role_local_semantic_masks",
    "SEMANTIC_CLASS_COUNT",
    "TRANSITION_INDICES",
    "TRANSITION_ONLY_CONTEXT",
    "RoleLocalTransitionIdentityCalibrator",
    "RoleLocalSemanticRankHead",
    "RoleLocalSemanticRankOutput",
    "RoleSemanticCalibrationOutput",
    "extract_role_local_semantic_features",
    "load_role_local_calibrator_checkpoint",
]
