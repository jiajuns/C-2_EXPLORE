"""Label-only teacher target aligned with the four formal consequences."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import torch

from graph_scorer.assignment import solve_assignment
from graph_scorer.consequence_contracts import (
    LOCAL_COVERAGE_GAIN_TARGET,
    PHYSICAL_COVERAGE_GAIN_TARGETS,
)
from graph_scorer.physical_switch import (
    derive_physical_switch_outcomes,
    derive_physical_switch_risk,
)
from graph_scorer.teacher.utility_teacher import DEFAULT_TEACHER_WEIGHTS


SCHEMA = "four_consequence_teacher_score.v2"
LEGACY_SCHEMA = "four_consequence_teacher_score.v1"


def teacher_contract(config: Mapping[str, Any]) -> Dict[str, Any]:
    targets = config.get("targets") or {}
    raw = targets.get("four_consequence_teacher_score")
    if not isinstance(raw, Mapping):
        return {"schema": SCHEMA, "enabled": False}
    contract = dict(raw)
    schema = contract.get("schema")
    expected = {
        "schema",
        "enabled",
        "base_teacher",
        "switch_risk_weight",
        "switch_risk_normalization",
        "teacher_scores_used_as_student_input",
    }
    if schema == SCHEMA:
        expected.update(
            {
                "base_communication_risk_weight",
                "communication_risk_weight",
            }
        )
    if set(contract) != expected:
        raise ValueError(
            "four-consequence teacher contract fields mismatch"
        )
    if schema not in {LEGACY_SCHEMA, SCHEMA}:
        raise ValueError("unsupported four-consequence teacher schema")
    if contract.get("enabled") is not True:
        raise ValueError(
            "declared four-consequence teacher contract must be enabled"
        )
    if contract.get("base_teacher") != (
        "existing_per_row_utility_gain_travel_comm"
    ):
        raise ValueError("four-consequence base teacher is unsupported")
    if contract.get("switch_risk_normalization") != "physical_unit_interval":
        raise ValueError("four-consequence Switch normalization is unsupported")
    if contract.get("teacher_scores_used_as_student_input") is not False:
        raise ValueError("teacher scores must remain label-only")
    weight = float(contract.get("switch_risk_weight", float("nan")))
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("four-consequence Switch weight must be positive")
    contract["switch_risk_weight"] = weight
    if schema == SCHEMA:
        base_comm_weight = float(
            contract.get("base_communication_risk_weight", float("nan"))
        )
        comm_weight = float(
            contract.get("communication_risk_weight", float("nan"))
        )
        if (
            not math.isfinite(base_comm_weight)
            or base_comm_weight < 0.0
            or not math.isfinite(comm_weight)
            or comm_weight <= base_comm_weight
        ):
            raise ValueError(
                "four-consequence Communication Risk weight must be finite "
                "and exceed the base teacher weight"
            )
        contract["base_communication_risk_weight"] = base_comm_weight
        contract["communication_risk_weight"] = comm_weight
    return contract


def require_teacher_contract(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the formal contract or fail instead of silently using 3 heads."""

    contract = teacher_contract(config)
    if contract.get("enabled") is not True:
        raise ValueError(
            "consequence-conditioned ScoreHead requires an enabled "
            "four-consequence teacher score contract"
        )
    return contract


def _assignment(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    solved = solve_assignment(scores, valid_mask=valid, maximize=True)
    assignment = torch.full(
        (scores.shape[0],), -1, dtype=torch.long, device=scores.device
    )
    for robot_index, frontier_index in solved["assignments"].items():
        assignment[int(robot_index)] = int(frontier_index)
    return assignment


def _normalize_per_row(
    value: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    positive_inf = torch.full_like(value, float("inf"))
    negative_inf = torch.full_like(value, float("-inf"))
    minimum = torch.where(valid, value, positive_inf).amin(
        dim=1, keepdim=True
    )
    maximum = torch.where(valid, value, negative_inf).amax(
        dim=1, keepdim=True
    )
    span = maximum - minimum
    usable = (
        valid.any(dim=1, keepdim=True)
        & torch.isfinite(span)
        & (span >= 1.0e-8)
    )
    normalized = (value - torch.where(
        usable, minimum, torch.zeros_like(minimum)
    )) / torch.where(usable, span, torch.ones_like(span))
    return torch.where(
        usable.expand_as(value), normalized.clamp(0.0, 1.0), 0.0
    )


def teacher_consequence_contributions(
    sample: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Dict[str, torch.Tensor]:
    """Return exact label-side signed terms for the four formal heads."""

    contract = require_teacher_contract(config)
    if sample.get("teacher_norm_mode") not in {None, "per_row"}:
        raise ValueError(
            "four-consequence contributions require per-row teacher normalization"
        )
    raw_scores = sample.get("teacher_scores")
    if raw_scores is None:
        raise KeyError("four-consequence contributions require teacher_scores")
    valid_value = sample.get("score_valid_mask")
    if valid_value is None:
        valid_value = sample.get("label_mask", sample.get("valid_mask"))
    if valid_value is None:
        raise KeyError("four-consequence contributions require a valid mask")
    shape = tuple(torch.as_tensor(raw_scores).shape)
    valid = torch.as_tensor(valid_value, dtype=torch.bool).detach().cpu()
    if len(shape) != 2 or tuple(valid.shape) != shape:
        raise ValueError("four-consequence contribution score/mask mismatch")

    configured_gain = str(
        ((config.get("targets") or {}).get(
            "opportunity_target", LOCAL_COVERAGE_GAIN_TARGET
        ) or LOCAL_COVERAGE_GAIN_TARGET)
    ).strip()
    gain_name = (
        LOCAL_COVERAGE_GAIN_TARGET
        if configured_gain.lower() in {"auto", "legacy"}
        else configured_gain
    )
    if gain_name not in PHYSICAL_COVERAGE_GAIN_TARGETS:
        raise ValueError(
            "four-consequence teacher requires a physical Coverage target; "
            f"got {gain_name!r}"
        )
    gain_value = sample.get(gain_name)
    gain_mask_value = sample.get(f"{gain_name}_mask")
    if gain_mask_value is None and gain_name == "future_coverage_gain":
        gain_mask_value = valid
    travel_value = sample.get("future_executed_path_length")
    if any(
        value is None
        for value in (gain_value, gain_mask_value, travel_value)
    ):
        raise KeyError(
            "four-consequence contributions require configured Gain/Travel "
            f"labels: {gain_name!r}"
        )
    gain = torch.as_tensor(gain_value, dtype=torch.float32).detach().cpu()
    gain_measured = torch.as_tensor(
        gain_mask_value, dtype=torch.bool
    ).detach().cpu()
    travel = torch.as_tensor(
        travel_value, dtype=torch.float32
    ).detach().cpu()
    if any(tuple(value.shape) != shape for value in (gain, gain_measured, travel)):
        raise ValueError("four-consequence Gain/Travel contribution shape mismatch")
    observed_gain = gain[gain_measured & valid & torch.isfinite(gain)]
    fill_gain = (
        observed_gain.mean()
        if observed_gain.numel() > 0
        else gain.new_zeros(())
    )
    gain_filled = torch.where(gain_measured, gain, fill_gain)

    comm_labels = sample.get("comm_labels")
    if not isinstance(comm_labels, Mapping) or comm_labels.get(
        "comm_risk"
    ) is None:
        raise KeyError(
            "four-consequence contributions require comm_labels.comm_risk"
        )
    communication_risk = torch.as_tensor(
        comm_labels["comm_risk"], dtype=torch.float32
    ).detach().cpu()
    if tuple(communication_risk.shape) != shape:
        raise ValueError("four-consequence Communication contribution shape mismatch")

    switch_labels, switch_measured = derive_physical_switch_outcomes(sample)
    switch_risk = derive_physical_switch_risk(switch_labels, config)
    switch_required = torch.as_tensor(
        switch_labels["switch_required_ij"], dtype=torch.bool
    )
    switch_usable = (
        valid
        & switch_measured.to(torch.bool)
        & switch_required
        & torch.isfinite(switch_risk)
    )
    effective_switch = torch.where(
        switch_usable, switch_risk, torch.zeros_like(switch_risk)
    )
    comm_weight = float(
        contract.get(
            "communication_risk_weight",
            DEFAULT_TEACHER_WEIGHTS["w_comm_risk"],
        )
    )
    contributions = {
        "coverage_gain": _normalize_per_row(gain_filled, valid),
        "travel_cost": -float(DEFAULT_TEACHER_WEIGHTS["w_path"])
        * _normalize_per_row(travel, valid),
        "communication_risk": -comm_weight * communication_risk,
        "target_switching_risk": -float(contract["switch_risk_weight"])
        * effective_switch,
    }
    return {
        name: value.masked_fill(~valid, 0.0)
        for name, value in contributions.items()
    }


def resolve_teacher_targets(
    sample: Mapping[str, Any],
    config: Mapping[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Return teacher score/assignment after label-only Switch augmentation.

    The saved sample is never modified. Gain, Travel and Communication Risk
    are already present in the existing per-row utility teacher; this function
    adds the missing fourth physical consequence using the same decision-state
    keep-versus-switch label used to supervise the prediction head.
    """

    raw_scores = sample.get("teacher_scores")
    if raw_scores is None:
        raise KeyError("four-consequence teacher requires teacher_scores")
    valid_value = sample.get("score_valid_mask")
    if valid_value is None:
        valid_value = sample.get("label_mask", sample.get("valid_mask"))
    if valid_value is None:
        raise KeyError("four-consequence teacher requires a valid mask")
    scores = torch.as_tensor(raw_scores, dtype=torch.float32).detach().cpu()
    valid = torch.as_tensor(valid_value, dtype=torch.bool).detach().cpu()
    if scores.dim() != 2 or tuple(scores.shape) != tuple(valid.shape):
        raise ValueError("four-consequence teacher score/mask shape mismatch")
    contract = teacher_contract(config)
    if contract.get("enabled") is not True:
        raw_assignment = sample.get("teacher_assignment")
        if raw_assignment is None:
            raw_assignment = _assignment(scores, valid)
        return (
            scores.masked_fill(~valid, -1.0e9),
            torch.as_tensor(raw_assignment, dtype=torch.long).detach().cpu(),
            contract,
        )

    labels, measured = derive_physical_switch_outcomes(sample)
    risk = derive_physical_switch_risk(labels, config)
    required = torch.as_tensor(
        labels["switch_required_ij"], dtype=torch.bool
    )
    if any(
        tuple(value.shape) != tuple(scores.shape)
        for value in (risk, measured, required)
    ):
        raise ValueError("four-consequence Switch target shape mismatch")
    usable = valid & measured.to(torch.bool) & required & torch.isfinite(risk)
    effective_risk = torch.where(usable, risk, torch.zeros_like(risk))
    adjusted = scores - float(contract["switch_risk_weight"]) * effective_risk
    communication_delta_max_abs = 0.0
    if contract.get("schema") == SCHEMA:
        comm_labels = sample.get("comm_labels")
        if not isinstance(comm_labels, Mapping) or comm_labels.get(
            "comm_risk"
        ) is None:
            raise KeyError(
                "four-consequence v2 teacher requires comm_labels.comm_risk"
            )
        communication_risk = torch.as_tensor(
            comm_labels["comm_risk"], dtype=torch.float32
        ).detach().cpu()
        if tuple(communication_risk.shape) != tuple(scores.shape):
            raise ValueError(
                "four-consequence Communication Risk target shape mismatch"
            )
        if bool(valid.any()) and not bool(
            torch.isfinite(communication_risk[valid]).all()
        ):
            raise ValueError(
                "four-consequence Communication Risk must be finite on valid cells"
            )
        communication_adjustment = (
            float(contract["base_communication_risk_weight"])
            - float(contract["communication_risk_weight"])
        ) * communication_risk
        adjusted = adjusted + torch.where(
            valid,
            communication_adjustment,
            torch.zeros_like(communication_adjustment),
        )
        communication_delta_max_abs = float(
            communication_adjustment[valid].abs().max().item()
            if bool(valid.any())
            else 0.0
        )
    adjusted = adjusted.masked_fill(~valid, -1.0e9)
    assignment = _assignment(adjusted, valid)
    audit = {
        **contract,
        "switch_supported_cells": int(usable.sum().item()),
        "switch_risk_nonzero_cells": int(
            (effective_risk.abs() > 0.0).sum().item()
        ),
        "communication_risk_delta_max_abs": communication_delta_max_abs,
        "score_delta_max_abs": float(
            (adjusted[valid] - scores[valid]).abs().max().item()
            if bool(valid.any())
            else 0.0
        ),
        "original_sample_mutated": False,
    }
    return adjusted, assignment, audit


__all__ = [
    "LEGACY_SCHEMA",
    "SCHEMA",
    "require_teacher_contract",
    "resolve_teacher_targets",
    "teacher_consequence_contributions",
    "teacher_contract",
]
