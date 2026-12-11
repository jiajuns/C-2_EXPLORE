"""Auditable consequence summaries for the frontier selected per robot.

This module is intentionally separate from assignment decoding.  It reports
what validated auxiliary heads predict about an already selected frontier; it
does not imply that those heads caused the ScoreHead/Hungarian decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import torch

from graph_scorer.training.aux_head_acceptance import (
    binding_derived_validated_heads,
)

from graph_scorer.model.consequence_score_fusion import CONSEQUENCE_NAMES

from .random_audit import audit_assignment_against_feasible_random


@dataclass(frozen=True)
class _ConsequenceSpec:
    output_keys: tuple[str, ...]
    trained_heads: tuple[str, ...]
    unit: str
    higher_is_better: bool


_SPECS = {
    "coverage_gain": _ConsequenceSpec(
        output_keys=("delta_frontier_opportunity_raw", "coverage_gain"),
        trained_heads=("opportunity",),
        unit="m^2",
        higher_is_better=True,
    ),
    "travel_cost": _ConsequenceSpec(
        output_keys=("future_executed_path_length", "travel_cost"),
        trained_heads=("travel_cost_residual",),
        unit="m",
        higher_is_better=False,
    ),
    "communication_risk": _ConsequenceSpec(
        output_keys=("comm_risk",),
        trained_heads=("comm_residual",),
        unit="probability",
        higher_is_better=False,
    ),
    "target_switching_risk": _ConsequenceSpec(
        output_keys=("physical_switch_risk", "target_switching_risk"),
        trained_heads=("physical_switch",),
        unit="adverse_component_fraction",
        higher_is_better=False,
    ),
}

_PHYSICAL_SWITCH_COMPONENT_UNITS = {
    "local_gain_delta_m2": "m^2",
    "travel_cost_delta_m": "m",
    "comm_risk_delta": "probability_delta",
    "progress_rate_delta": "rate_delta",
    "remaining_distance_delta_m": "m",
}


def _as_pair_matrix(value: Any, *, name: str, shape: tuple[int, int]) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu().to(dtype=torch.float32)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(
            f"consequence explanation {name} shape {tuple(tensor.shape)} != {shape}"
        )
    return tensor


def _first_prediction(
    aux_predictions: Mapping[str, Any],
    keys: Sequence[str],
) -> tuple[Optional[str], Any]:
    for key in keys:
        if aux_predictions.get(key) is not None:
            return key, aux_predictions[key]
    return None, None


def _physical_gain(
    prediction: torch.Tensor,
    aux_contract: Optional[Mapping[str, Any]],
) -> torch.Tensor:
    opportunity_contract = (
        ((aux_contract or {}).get("head_contracts") or {}).get("opportunity")
        or {}
    )
    transform = str(
        opportunity_contract.get(
            "target_transform",
            (aux_contract or {}).get("head_transform", "none"),
        )
        or "none"
    ).strip().lower()
    if transform == "signed_sqrt":
        return torch.sign(prediction) * prediction.abs().square()
    if transform not in {"none", "identity"}:
        raise ValueError(f"unsupported coverage-gain head transform {transform!r}")
    return prediction


def _rank_summary(
    row: torch.Tensor,
    valid: torch.Tensor,
    chosen_idx: int,
    *,
    higher_is_better: bool,
) -> Dict[str, Any]:
    usable = valid & torch.isfinite(row)
    indices = torch.where(usable)[0]
    if chosen_idx < 0 or chosen_idx >= row.numel() or not bool(usable[chosen_idx]):
        raise ValueError("chosen frontier must be valid and finite for consequence ranking")
    values = row[indices]
    chosen = float(row[chosen_idx].item())
    if higher_is_better:
        better = values > chosen
        best_pos = int(values.argmax().item())
        best_value = float(values[best_pos].item())
        regret = best_value - chosen
    else:
        better = values < chosen
        best_pos = int(values.argmin().item())
        best_value = float(values[best_pos].item())
        regret = chosen - best_value
    rank = 1 + int(better.sum().item())
    count = int(indices.numel())
    percentile = 1.0 if count <= 1 else 1.0 - float(rank - 1) / float(count - 1)
    return {
        "value": chosen,
        "rank": rank,
        "candidate_count": count,
        "rank_percentile": percentile,
        "best_frontier_index": int(indices[best_pos].item()),
        "best_value": best_value,
        "regret_to_row_best": max(float(regret), 0.0),
        "row_median": float(values.median().item()),
    }


def _frontier_xy(value: Any) -> list[float]:
    centroid = getattr(value, "centroid", value)
    if isinstance(centroid, Mapping):
        centroid = centroid.get("centroid", centroid)
    try:
        return [float(centroid[0]), float(centroid[1])]
    except (TypeError, ValueError, IndexError, KeyError):
        return [float(centroid.x), float(centroid.y)]


def build_assignment_consequence_explanations(
    assignments: Mapping[int, int],
    valid_mask: Any,
    *,
    robot_names: Sequence[str],
    frontier_xys: Sequence[Any],
    aux_predictions: Optional[Mapping[str, Any]],
    aux_contract: Optional[Mapping[str, Any]],
    validated_heads: Optional[Iterable[str]] = None,
    scores: Any = None,
    score_decomposition: Optional[Mapping[str, Any]] = None,
    audit_group_id: Optional[str] = None,
    selection_attribution: str = "audit_only_not_causal",
) -> Dict[str, Any]:
    """Summarize validated consequences for each assigned robot/frontier.

    ``trained_heads`` proves only that a checkpoint received supervision;
    ``validated_heads`` (or ``aux_contract.validated_heads``) must separately
    prove that a head passed its held-out acceptance gate.  Randomly
    initialized, trained-but-rejected, or contract-less outputs are reported
    as unavailable instead of being presented as evidence.
    """

    mask = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)
    if mask.dim() != 2:
        raise ValueError(f"valid_mask must be [N, M], got {tuple(mask.shape)}")
    shape = (int(mask.shape[0]), int(mask.shape[1]))
    if len(robot_names) < shape[0]:
        raise ValueError("robot_names is shorter than valid_mask rows")
    if len(frontier_xys) < shape[1]:
        raise ValueError("frontier_xys is shorter than valid_mask columns")

    aux = aux_predictions or {}
    trained = set(str(name) for name in ((aux_contract or {}).get("trained_heads") or ()))
    bound_validated = set(
        binding_derived_validated_heads(aux_contract or {})
    )
    if validated_heads is None:
        validated = bound_validated
    else:
        # A caller may deliberately hide an accepted head, but cannot elevate
        # an unbound/raw-name head into validated evidence.
        validated = bound_validated.intersection(
            str(name) for name in validated_heads
        )

    score_matrix = (
        None
        if scores is None
        else _as_pair_matrix(scores, name="scores", shape=shape)
    )
    decomposition_matrices: Optional[Dict[str, Any]] = None
    if score_decomposition is not None:
        base = _as_pair_matrix(
            score_decomposition.get("base_score"),
            name="score_decomposition.base_score",
            shape=shape,
        )
        signed = score_decomposition.get("signed_contributions")
        if not isinstance(signed, Mapping):
            raise ValueError(
                "score_decomposition must contain signed_contributions"
            )
        names = tuple(
            str(name)
            for name in score_decomposition.get("outcome_order", ())
        )
        if names not in {
            (
                "opportunity",
                "reachability",
                "detour",
                "travel",
                "comm",
            ),
            tuple(CONSEQUENCE_NAMES),
        }:
            raise ValueError("score_decomposition outcome order is invalid")
        contributions = {
            name: _as_pair_matrix(
                signed.get(name),
                name=f"score_decomposition.signed_contributions.{name}",
                shape=shape,
            )
            for name in names
        }
        reported = _as_pair_matrix(
            score_decomposition.get("reconstructed_score"),
            name="score_decomposition.reconstructed_score",
            shape=shape,
        )
        mode = str(score_decomposition.get("decomposition_mode", "additive"))
        if mode == "direct_leave_one_feature_out_recompute":
            reconstructed = reported
        else:
            reconstructed = base + sum(
                (contributions[name] for name in names),
                torch.zeros_like(base),
            )
            finite = torch.isfinite(reported) & torch.isfinite(reconstructed)
            if not torch.equal(reported[finite], reconstructed[finite]):
                raise ValueError(
                    "score_decomposition does not exactly reconstruct"
                )
        decomposition_matrices = {
            "base": base,
            "contributions": contributions,
            "reconstructed": reported,
            "outcome_order": names,
            "mode": mode,
        }
    prepared: Dict[str, tuple[Optional[str], Optional[torch.Tensor], str]] = {}
    for consequence, spec in _SPECS.items():
        output_key, raw = _first_prediction(aux, spec.output_keys)
        matching_trained = trained.intersection(spec.trained_heads)
        matching_validated = validated.intersection(spec.trained_heads)
        if output_key is None:
            prepared[consequence] = (None, None, "prediction_missing")
        elif aux_contract is None:
            prepared[consequence] = (output_key, None, "aux_contract_missing")
        elif not matching_trained:
            prepared[consequence] = (output_key, None, "head_not_trained")
        elif not matching_validated:
            prepared[consequence] = (
                output_key,
                None,
                "head_not_acceptance_validated",
            )
        else:
            matrix = _as_pair_matrix(raw, name=output_key, shape=shape)
            if consequence == "coverage_gain":
                opportunity_contract = (
                    ((aux_contract or {}).get("head_contracts") or {}).get(
                        "opportunity"
                    )
                    or {}
                )
                target = str(
                    opportunity_contract.get(
                        "target_name",
                        (aux_contract or {}).get("head_target", ""),
                    )
                    or ""
                )
                if target not in {
                    "target_local_unknown_to_known_gain",
                    "future_coverage_gain",
                }:
                    prepared[consequence] = (
                        output_key,
                        None,
                        "coverage_target_not_physical_or_unspecified",
                    )
                    continue
                matrix = _physical_gain(matrix, aux_contract)
            prepared[consequence] = (output_key, matrix, "available")

    physical_switch_available = None
    raw_switch_available = aux.get("physical_switch_available_mask")
    if raw_switch_available is not None:
        physical_switch_available = torch.as_tensor(
            raw_switch_available
        ).detach().cpu().to(dtype=torch.bool)
        if tuple(physical_switch_available.shape) != shape:
            raise ValueError(
                "consequence explanation physical_switch_available_mask shape "
                f"{tuple(physical_switch_available.shape)} != {shape}"
            )
    physical_switch_deltas = None
    raw_switch_deltas = aux.get("physical_switch_deltas")
    if raw_switch_deltas is not None:
        physical_switch_deltas = torch.as_tensor(
            raw_switch_deltas
        ).detach().cpu().to(dtype=torch.float32)
        if tuple(physical_switch_deltas.shape) != (*shape, 5):
            raise ValueError(
                "consequence explanation physical_switch_deltas shape "
                f"{tuple(physical_switch_deltas.shape)} != {(*shape, 5)}"
            )
    physical_switch_contract = (
        ((aux_contract or {}).get("head_contracts") or {}).get(
            "physical_switch"
        )
        or {}
    )
    physical_switch_components = tuple(
        str(name)
        for name in physical_switch_contract.get(
            "components", tuple(_PHYSICAL_SWITCH_COMPONENT_UNITS)
        )
    )
    if len(physical_switch_components) != 5:
        raise ValueError("physical switch contract must name exactly five components")

    robots: Dict[str, Any] = {}
    assigned_complete = []
    for robot_idx in range(shape[0]):
        robot_name = str(robot_names[robot_idx])
        frontier_idx = int(assignments.get(robot_idx, -1))
        if frontier_idx < 0:
            robots[robot_name] = {
                "assigned": False,
                "frontier_index": -1,
                "consequences_complete": False,
                "predictions": {},
            }
            continue
        if frontier_idx >= shape[1] or not bool(mask[robot_idx, frontier_idx]):
            raise ValueError(
                f"assignment ({robot_idx}, {frontier_idx}) is outside the valid mask"
            )
        xy = _frontier_xy(frontier_xys[frontier_idx])

        predictions: Dict[str, Any] = {}
        for consequence, spec in _SPECS.items():
            output_key, matrix, reason = prepared[consequence]
            if matrix is None:
                predictions[consequence] = {
                    "available": False,
                    "reason": reason,
                    "output_key": output_key,
                    "unit": spec.unit,
                    "direction": (
                        "higher_is_better" if spec.higher_is_better else "lower_is_better"
                    ),
                }
                continue
            consequence_mask = mask[robot_idx]
            if consequence == "target_switching_risk" and (
                physical_switch_available is not None
            ):
                consequence_mask = consequence_mask & physical_switch_available[
                    robot_idx
                ]
                if not bool(consequence_mask[frontier_idx]):
                    predictions[consequence] = {
                        "available": False,
                        "reason": "locked_target_unavailable",
                        "output_key": output_key,
                        "unit": spec.unit,
                        "direction": "lower_is_better",
                    }
                    continue
            summary = _rank_summary(
                matrix[robot_idx],
                consequence_mask,
                frontier_idx,
                higher_is_better=spec.higher_is_better,
            )
            predictions[consequence] = {
                "available": True,
                "output_key": output_key,
                "unit": spec.unit,
                "direction": (
                    "higher_is_better" if spec.higher_is_better else "lower_is_better"
                ),
                **summary,
            }
            if (
                consequence == "target_switching_risk"
                and physical_switch_deltas is not None
            ):
                predictions[consequence]["physical_deltas_vs_keep"] = {
                    name: {
                        "value": float(
                            physical_switch_deltas[
                                robot_idx, frontier_idx, component_index
                            ].item()
                        ),
                        "unit": _PHYSICAL_SWITCH_COMPONENT_UNITS.get(
                            name, "contract_native_unit"
                        ),
                        "difference_order": "candidate_minus_keep",
                    }
                    for component_index, name in enumerate(
                        physical_switch_components
                    )
                }

        complete = all(item["available"] for item in predictions.values())
        assigned_complete.append(complete)
        robot_report: Dict[str, Any] = {
            "assigned": True,
            "frontier_index": frontier_idx,
            "frontier_xy": xy,
            "consequences_complete": complete,
            "predictions": predictions,
        }
        if score_matrix is not None:
            robot_report["selection_score"] = _rank_summary(
                score_matrix[robot_idx],
                mask[robot_idx],
                frontier_idx,
                higher_is_better=True,
            )
        if decomposition_matrices is not None:
            base = decomposition_matrices["base"]
            contributions = decomposition_matrices["contributions"]
            reconstructed = decomposition_matrices["reconstructed"]
            robot_report["score_decomposition"] = {
                "attribution": (
                    "same_checkpoint_full_minus_no_head_effect"
                    if decomposition_matrices["mode"]
                    == "direct_leave_one_feature_out_recompute"
                    else "outcome_decomposed_score_before_hungarian"
                ),
                "base_score": float(base[robot_idx, frontier_idx].item()),
                "signed_contributions": {
                    name: float(
                        contributions[name][robot_idx, frontier_idx].item()
                    )
                    for name in decomposition_matrices["outcome_order"]
                },
                "reconstructed_score": float(
                    reconstructed[robot_idx, frontier_idx].item()
                ),
            }
        robots[robot_name] = robot_report

    switch_audit_eligible = all(
        int(assignments.get(robot_idx, -1)) < 0
        or physical_switch_available is None
        or bool(
            physical_switch_available[
                robot_idx, int(assignments.get(robot_idx, -1))
            ]
        )
        for robot_idx in range(shape[0])
    )
    random_matrices = {
        name: matrix
        for name, (_output_key, matrix, _reason) in prepared.items()
        if matrix is not None
        and (name != "target_switching_risk" or switch_audit_eligible)
    }
    random_metadata = {
        name: {
            "unit": _SPECS[name].unit,
            "direction": (
                "higher_is_better"
                if _SPECS[name].higher_is_better
                else "lower_is_better"
            ),
        }
        for name in random_matrices
    }
    random_audit = (
        audit_assignment_against_feasible_random(
            assignments,
            mask,
            random_matrices,
            random_metadata,
        )
        if random_matrices
        else {
            "available": False,
            "reason": "no_acceptance_validated_consequence_matrix",
            "uniform_over": "complete_feasible_one_to_one_assignments",
            "consequences": {},
        }
    )
    if audit_group_id is not None:
        random_audit["group_id"] = str(audit_group_id)

    allowed_attribution = {
        "audit_only_not_causal",
        "validated_physical_rerank_before_hungarian",
        "outcome_decomposed_score_before_hungarian",
    }
    if str(selection_attribution) not in allowed_attribution:
        raise ValueError(
            f"unsupported consequence selection attribution "
            f"{selection_attribution!r}"
        )
    return {
        "schema_version": 1,
        "selection_attribution": str(selection_attribution),
        "score_decomposition_available": decomposition_matrices is not None,
        "required_consequences": list(_SPECS),
        "trained_heads": sorted(trained),
        "validated_heads": sorted(validated),
        "complete_for_all_assignments": bool(assigned_complete)
        and all(assigned_complete),
        "feasible_random_assignment_audit": random_audit,
        "robots": robots,
    }
