"""Frozen six-arm visual-completion controls used by training and inference."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence

import torch


VISUAL_COMPLETION_ARM_GATES: Dict[str, Dict[str, float]] = {
    "geometry": {"g_map": 1.0, "g_vis": 0.0, "g_depth": 0.0, "g_feat": 0.0, "g_sem": 0.0},
    "depth": {"g_map": 1.0, "g_vis": 1.0, "g_depth": 1.0, "g_feat": 0.0, "g_sem": 0.0},
    "feature": {"g_map": 1.0, "g_vis": 1.0, "g_depth": 1.0, "g_feat": 1.0, "g_sem": 0.0},
    "full": {"g_map": 1.0, "g_vis": 1.0, "g_depth": 1.0, "g_feat": 1.0, "g_sem": 1.0},
    "shuffled": {"g_map": 1.0, "g_vis": 1.0, "g_depth": 1.0, "g_feat": 1.0, "g_sem": 1.0},
    "mask_view_count_only": {"g_map": 1.0, "g_vis": 1.0, "g_depth": 1.0, "g_feat": 1.0, "g_sem": 1.0},
}

VISUAL_MODALITY_INPUT_NAMES = (
    "depth_patch", "feature_patch", "semantic_patch",
    "depth_availability", "rgb_availability", "semantic_availability",
    "depth_confidence", "feature_confidence", "semantic_confidence",
)

VISUAL_CONTENT_INPUT_NAMES = (
    "depth_patch",
    "feature_patch",
    "semantic_patch",
)


def stable_visual_arm_seed(value: Any) -> int:
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def validate_visual_completion_arm_gates(
    arm: str, gates: Mapping[str, float]
) -> None:
    name = str(arm)
    if name not in VISUAL_COMPLETION_ARM_GATES:
        raise ValueError(f"unsupported visual completion arm {name!r}")
    expected = VISUAL_COMPLETION_ARM_GATES[name]
    actual = {key: float(gates[key]) for key in expected}
    if actual != expected:
        raise ValueError(
            f"visual completion arm {name!r} gates differ from frozen protocol"
        )


def apply_visual_completion_arm(
    inputs: Mapping[str, torch.Tensor],
    *,
    arm: str,
    shuffle_seed: int = 0,
    shuffle_fields: Optional[Sequence[str]] = None,
    mask_content_fields: Optional[Sequence[str]] = None,
    mask_geometry_content: bool = True,
) -> Dict[str, torch.Tensor]:
    """Apply a deterministic matched-arm content transform to pair inputs.

    The optional field scopes are intentionally opt-in.  Their ``None``
    defaults preserve the frozen six-arm protocol byte-for-byte, while a
    semantic-contribution experiment can shuffle only semantic content and
    its support masks without corrupting aligned depth/RGB evidence.
    """

    name = str(arm)
    if name not in VISUAL_COMPLETION_ARM_GATES:
        raise ValueError(f"unsupported visual completion arm {name!r}")
    output: MutableMapping[str, torch.Tensor] = dict(inputs)
    geometry = output.get("geometry_patch")
    if geometry is None or geometry.dim() < 5:
        raise ValueError("visual arm transform requires geometry_patch [N,M,C,H,W]")

    if name == "mask_view_count_only":
        fields = _validated_field_scope(
            mask_content_fields,
            default=VISUAL_CONTENT_INPUT_NAMES,
            allowed=VISUAL_CONTENT_INPUT_NAMES,
            name="mask_content_fields",
        )
        for field in fields:
            value = output.get(field)
            if value is not None:
                output[field] = torch.zeros_like(value)
        if bool(mask_geometry_content):
            if geometry.size(-3) < 6:
                raise ValueError(
                    "mask/view-count control requires seven-channel geometry"
                )
            masked_geometry = geometry.clone()
            # Keep hard-map channels, view_count and path_tube.  Height/age are
            # content-bearing camera values and are removed from this control.
            masked_geometry[..., 3, :, :] = 0
            masked_geometry[..., 5, :, :] = 0
            output["geometry_patch"] = masked_geometry
    elif name == "shuffled":
        n, m = map(int, geometry.shape[:2])
        pair_count = n * m
        if pair_count < 2:
            raise ValueError("shuffled control requires at least two robot-frontier pairs")
        generator = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
        permutation = torch.randperm(pair_count, generator=generator)
        if torch.equal(permutation, torch.arange(pair_count)):
            permutation = torch.roll(permutation, shifts=1)
        fields = _validated_field_scope(
            shuffle_fields,
            default=VISUAL_MODALITY_INPUT_NAMES,
            allowed=VISUAL_MODALITY_INPUT_NAMES,
            name="shuffle_fields",
        )
        for field in fields:
            value = output.get(field)
            if value is None:
                continue
            flat = value.reshape(pair_count, *value.shape[2:])
            output[field] = flat[permutation.to(device=value.device)].reshape_as(value)
    return dict(output)


def _validated_field_scope(
    value: Optional[Sequence[str]],
    *,
    default: Sequence[str],
    allowed: Sequence[str],
    name: str,
) -> tuple[str, ...]:
    fields = tuple(default if value is None else (str(field) for field in value))
    if not fields or len(set(fields)) != len(fields):
        raise ValueError(f"{name} must be non-empty and unique")
    unknown = sorted(set(fields) - set(allowed))
    if unknown:
        raise ValueError(f"{name} contains unsupported fields: {unknown}")
    return fields


__all__ = [
    "VISUAL_COMPLETION_ARM_GATES",
    "VISUAL_CONTENT_INPUT_NAMES",
    "VISUAL_MODALITY_INPUT_NAMES",
    "apply_visual_completion_arm",
    "stable_visual_arm_seed",
    "validate_visual_completion_arm_gates",
]
