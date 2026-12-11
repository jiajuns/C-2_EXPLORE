"""Shared switch-advantage target and contract semantics."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import torch


SWITCH_ADVANTAGE_DEFAULT_SCALE = 0.63
SWITCH_ADVANTAGE_TARGET_NAME = "switch_value_ij_minus_keep_value_i"
SWITCH_ADVANTAGE_REPLAN_BILLING = "environment"


def switch_advantage_scale(config: Mapping[str, Any] | None) -> float:
    """Return the positive, zero-preserving target normalization scale."""

    loss_cfg = (config or {}).get("loss") or {}
    scale = float(loss_cfg.get("switch_advantage_scale", SWITCH_ADVANTAGE_DEFAULT_SCALE))
    if scale <= 0.0:
        raise ValueError("loss.switch_advantage_scale must be > 0")
    return scale


def derive_switch_advantage_target(sample: Mapping[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derive raw signed advantage and its usable-cell mask from a v59 sample.

    The collector stores the unclipped one-step ``switch_value_ij`` directly,
    so the signed target is recoverable without using clipped regret:

        A_ij = switch_value_ij - keep_value_i

    ``switch_regret_ij`` is intentionally ignored because favorable switches
    all collapse to zero there.  The collector's hysteresis margin is therefore
    excluded from this target.  Same-as-locked cells remain measured and are
    pinned to the exact indifference value zero.
    """

    labels = sample.get("switch_regret_labels")
    if not isinstance(labels, Mapping):
        raise KeyError("switch-advantage target requires switch_regret_labels")
    missing = [
        key
        for key in ("switch_value_ij", "keep_value_i", "same_as_locked_target_ij")
        if labels.get(key) is None
    ]
    if missing:
        raise KeyError(f"switch-advantage target missing stored fields: {missing}")
    if sample.get("switch_regret_mask") is None:
        raise KeyError("switch-advantage target requires switch_regret_mask")

    valid_value = sample.get("label_mask", sample.get("valid_mask"))
    if valid_value is None:
        raise KeyError("switch-advantage target requires valid_mask/label_mask")
    valid_mask = torch.as_tensor(valid_value, dtype=torch.bool)
    switch_value = torch.as_tensor(labels["switch_value_ij"], dtype=torch.float32)
    keep_value = torch.as_tensor(labels["keep_value_i"], dtype=torch.float32)
    same_as_locked = torch.as_tensor(labels["same_as_locked_target_ij"], dtype=torch.bool)
    measured_mask = torch.as_tensor(sample["switch_regret_mask"], dtype=torch.bool)

    if valid_mask.dim() != 2:
        raise ValueError(f"switch-advantage valid mask must be [N, M], got {tuple(valid_mask.shape)}")
    shape = tuple(valid_mask.shape)
    for name, tensor in (
        ("switch_value_ij", switch_value),
        ("same_as_locked_target_ij", same_as_locked),
        ("switch_regret_mask", measured_mask),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != valid mask shape {shape}")
    if keep_value.dim() != 1 or keep_value.numel() != shape[0]:
        raise ValueError(f"keep_value_i must be [N], got {tuple(keep_value.shape)}")

    advantage = switch_value - keep_value[:, None]
    # This is mathematically zero in collector output.  Pinning it removes any
    # serialization-rounding residue while keeping these cells in supervision.
    advantage = advantage.masked_fill(same_as_locked, 0.0)
    mask = valid_mask & measured_mask
    if bool(mask.any()) and not bool(torch.isfinite(advantage[mask]).all()):
        raise ValueError("switch-advantage target must be finite on measured valid cells")
    return advantage, mask


def switch_advantage_contract(scale: float) -> Dict[str, Any]:
    """Build checkpoint metadata required by the decoder's signed path."""

    if float(scale) <= 0.0:
        raise ValueError("switch-advantage contract scale must be > 0")
    return {
        "target_name": SWITCH_ADVANTAGE_TARGET_NAME,
        "signed": True,
        "scale": float(scale),
        "mean_shift": 0.0,
        "margin_excluded": True,
        "replan_cost_billing": SWITCH_ADVANTAGE_REPLAN_BILLING,
    }
