"""Causal, one-head-at-a-time interventions on decomposed public scores."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from graph_scorer.assignment import solve_assignment
from graph_scorer.model.outcome_decomposed_score import (
    OUTCOME_NAMES,
    OUTCOME_SIGNS,
)


OUTCOME_INTERVENTION_REPORT_SCHEMA = (
    "outcome_decomposed_hungarian_interventions_v1"
)
CONSEQUENCE_INTERVENTION_REPORT_SCHEMA = (
    "consequence_score_fusion_hungarian_interventions_v1"
)
OUTCOME_DECODER_CONTRACT_SCHEMA = "outcome_decomposed_decoder_contract.v1"
OUTCOME_SCORE_BENEFIT_GATE_SCHEMA = "outcome_head_score_benefit.v1"
OUTCOME_SCORE_BENEFIT_METRICS = (
    "teacher_team_score_gain",
    "score_pair_acc_delta",
    "assignment_pair_acc_delta",
)
OUTCOME_SCORE_BENEFIT_MINIMUMS = {
    "teacher_team_score_gain": 0.01,
    "score_pair_acc_delta": 0.01,
    "assignment_pair_acc_delta": 0.01,
}


def bare_hungarian_decoder_contract() -> Dict[str, Any]:
    """Return the only decoder contract accepted by the bare-score audit.

    Every field corresponds to a behavior-changing branch after the model's
    public score.  Keeping this mapping explicit prevents an intervention on
    ``predictions['scores']`` from being promoted when deployment actually
    feeds a reranked/private matrix to Hungarian.
    """

    return {
        "schema": OUTCOME_DECODER_CONTRACT_SCHEMA,
        "assignment_decode": "hungarian",
        "hungarian_input": "decode_assignment.effective_scores",
        "switch_penalty_alpha": 0.0,
        "switch_advantage_enabled": False,
        "comm_penalty_beta": 0.0,
        "consequence_rerank_weight": 0.0,
        "private_score_enabled": False,
        "prevent_all_noop_livelock": False,
    }


def validate_bare_hungarian_decoder_contract(
    value: Any,
) -> list[str]:
    """Return fail-closed errors for a post-score decoder contract."""

    if not isinstance(value, Mapping):
        return ["deployment_decoder_contract_missing"]
    expected = bare_hungarian_decoder_contract()
    errors = []
    if set(value) != set(expected):
        errors.append("deployment_decoder_contract_fields_mismatch")
    for name, expected_value in expected.items():
        if value.get(name) != expected_value:
            errors.append(f"deployment_decoder_contract_{name}_mismatch")
    return errors


def _matrix(value: Any, *, name: str, shape=None) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu().to(dtype=torch.float32)
    if tensor.dim() != 2:
        raise ValueError(f"{name} must have shape [N,M]")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} shape {tuple(tensor.shape)} != {tuple(shape)}")
    return tensor


def _decomposition_order(decomposition: Mapping[str, Any]) -> tuple[str, ...]:
    raw = decomposition.get("outcome_order", OUTCOME_NAMES)
    if not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError("score decomposition requires a non-empty outcome_order")
    order = tuple(str(name) for name in raw)
    if len(set(order)) != len(order):
        raise ValueError("score decomposition outcome_order must be unique")
    return order


def _decomposition_signs(
    decomposition: Mapping[str, Any], order: Sequence[str]
) -> Dict[str, float]:
    raw = decomposition.get("sign_by_outcome", OUTCOME_SIGNS)
    if not isinstance(raw, Mapping) or set(raw) != set(order):
        raise ValueError("score decomposition signs must match outcome_order")
    signs = {name: float(raw[name]) for name in order}
    if any(
        not math.isfinite(value) or value not in {-1.0, 1.0}
        for value in signs.values()
    ):
        raise ValueError("score decomposition signs must be finite +/-1")
    return signs


def score_with_disabled_outcomes(
    decomposition: Mapping[str, Any],
    disabled_outcomes: Sequence[str],
) -> torch.Tensor:
    """Return the exact score after neutralizing selected head features."""

    order = _decomposition_order(decomposition)
    unknown = sorted(set(disabled_outcomes) - set(order))
    if unknown:
        raise ValueError(f"unknown outcome contributions: {unknown}")
    mode = str(decomposition.get("decomposition_mode", "additive"))
    if mode == "direct_leave_one_feature_out_recompute":
        if not disabled_outcomes:
            return _matrix(
                decomposition.get("score", decomposition.get("reconstructed_score")),
                name="score",
            )
        if len(disabled_outcomes) != 1:
            raise ValueError(
                "conditioned ScoreHead stores exact single-head "
                "counterfactuals only"
            )
        counterfactuals = decomposition.get(
            "counterfactual_scores_without_outcome"
        )
        if not isinstance(counterfactuals, Mapping):
            raise ValueError(
                "conditioned ScoreHead has no counterfactual score mapping"
            )
        full = _matrix(
            decomposition.get("score", decomposition.get("reconstructed_score")),
            name="score",
        )
        name = str(disabled_outcomes[0])
        return _matrix(
            counterfactuals.get(name),
            name=f"counterfactual_scores_without_outcome.{name}",
            shape=full.shape,
        )
    base = _matrix(decomposition.get("base_score"), name="base_score")
    contributions = decomposition.get("additive_contributions")
    ordered_model_additions = isinstance(contributions, Mapping)
    if not ordered_model_additions:
        contributions = decomposition.get("signed_contributions")
    if not isinstance(contributions, Mapping):
        raise ValueError("decomposition has no signed_contributions mapping")
    disabled = set(disabled_outcomes)
    reconstructed = base
    contribution_sum = torch.zeros_like(base)
    for name in order:
        contribution = _matrix(
            contributions.get(name),
            name=f"additive_contributions.{name}",
            shape=base.shape,
        )
        if name not in disabled:
            if ordered_model_additions:
                # Independent ScoreHead architectures use this same declared
                # order inside the model.  Preserving the left-associated
                # additions makes the full replay bit-exact and supports
                # arbitrary head subsets.
                reconstructed = reconstructed + contribution
            else:
                contribution_sum = contribution_sum + contribution
    if ordered_model_additions:
        return reconstructed
    # Legacy OutcomeDecomposedScore accumulates its five contributions first
    # and adds the base once; retain that exact floating-point tree.
    return base + contribution_sum


def _team_score(score: torch.Tensor, assignments: Mapping[int, int]) -> float:
    return float(
        sum(float(score[int(row), int(column)].item()) for row, column in assignments.items())
    )


def _teacher_alignment_metrics(
    score: Any,
    teacher_scores: Any,
    teacher_assignment: Any,
    valid_mask: Any,
    *,
    rank_epsilon: float,
) -> Dict[str, Any]:
    """Measure one score matrix against the held-out teacher decision.

    The returned sufficient statistics deliberately cover both layers that a
    consequence head can help: direct pair ordering in the public score matrix
    and the one-to-one Hungarian assignment produced from that matrix.  They
    are kept as counts/sums so callers can aggregate by scene without treating
    correlated robot rows as independent samples.
    """

    predicted = _matrix(score, name="score")
    teacher = _matrix(
        teacher_scores,
        name="teacher_scores",
        shape=predicted.shape,
    )
    mask = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)
    if tuple(mask.shape) != tuple(predicted.shape):
        raise ValueError("valid_mask must match score shape")
    if not bool(torch.isfinite(teacher[mask]).all()):
        raise ValueError("teacher_scores must be finite on valid cells")
    epsilon = float(rank_epsilon)
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("rank_epsilon must be finite and non-negative")

    target_assignment = torch.as_tensor(teacher_assignment).detach().cpu()
    target_assignment = target_assignment.to(dtype=torch.long).reshape(-1)
    if target_assignment.shape != (predicted.shape[0],):
        raise ValueError("teacher_assignment must have shape [N]")
    assignments = solve_assignment(
        predicted,
        valid_mask=mask,
        maximize=True,
    )["assignments"]

    pair_correct = 0
    pair_total = 0
    for row in range(predicted.shape[0]):
        columns = torch.nonzero(mask[row], as_tuple=False).reshape(-1)
        for left_offset in range(max(int(columns.numel()) - 1, 0)):
            left = int(columns[left_offset].item())
            for right_offset in range(left_offset + 1, int(columns.numel())):
                right = int(columns[right_offset].item())
                teacher_delta = float(
                    (teacher[row, left] - teacher[row, right]).item()
                )
                if abs(teacher_delta) <= epsilon:
                    continue
                predicted_delta = float(
                    (predicted[row, left] - predicted[row, right]).item()
                )
                pair_total += 1
                pair_correct += int(predicted_delta * teacher_delta > 0.0)

    assignment_correct = 0
    assignment_total = 0
    regret_sum = 0.0
    regret_count = 0
    teacher_team_score = 0.0
    selected_count = 0
    for row in range(predicted.shape[0]):
        target_column = int(target_assignment[row].item())
        target_valid = (
            0 <= target_column < predicted.shape[1]
            and bool(mask[row, target_column])
        )
        selected_column = int(assignments.get(row, -1))
        selected_valid = (
            0 <= selected_column < predicted.shape[1]
            and bool(mask[row, selected_column])
        )
        if target_valid:
            assignment_total += 1
            assignment_correct += int(selected_column == target_column)
        if selected_valid:
            teacher_team_score += float(teacher[row, selected_column].item())
            selected_count += 1
            if target_valid:
                regret_sum += float(
                    (
                        teacher[row, target_column]
                        - teacher[row, selected_column]
                    ).item()
                )
                regret_count += 1

    return {
        "assignment": dict(assignments),
        "score_pair_correct": int(pair_correct),
        "score_pair_total": int(pair_total),
        "score_pair_acc": (
            None if pair_total <= 0 else float(pair_correct / pair_total)
        ),
        "assignment_pair_correct": int(assignment_correct),
        "assignment_pair_total": int(assignment_total),
        "assignment_pair_acc": (
            None
            if assignment_total <= 0
            else float(assignment_correct / assignment_total)
        ),
        "teacher_score_regret_sum": float(regret_sum),
        "teacher_score_regret_count": int(regret_count),
        "teacher_score_regret_mean": (
            None if regret_count <= 0 else float(regret_sum / regret_count)
        ),
        "teacher_team_score": float(teacher_team_score),
        "selected_count": int(selected_count),
    }


def audit_hungarian_outcome_interventions(
    decomposition: Mapping[str, Any],
    valid_mask: Any,
    *,
    teacher_scores: Optional[Any] = None,
    teacher_assignment: Optional[Any] = None,
    rank_epsilon: float = 0.05,
) -> Dict[str, Any]:
    """Disable each head and report its causal assignment effect.

    Additive v1 payloads remove one named term. Conditioned-ScoreHead payloads
    use the exact same-network score recomputed with one consequence feature
    neutralized. In both modes every other input and Hungarian constraint is
    fixed.
    """

    full_score = score_with_disabled_outcomes(decomposition, ())
    order = _decomposition_order(decomposition)
    signs = _decomposition_signs(decomposition, order)
    mask = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)
    if tuple(mask.shape) != tuple(full_score.shape):
        raise ValueError("valid_mask must match decomposed score shape")
    full_assignment = solve_assignment(
        full_score, valid_mask=mask, maximize=True
    )["assignments"]
    teacher_alignment_enabled = (
        teacher_scores is not None and teacher_assignment is not None
    )
    if (teacher_scores is None) != (teacher_assignment is None):
        raise ValueError(
            "teacher_scores and teacher_assignment must be supplied together"
        )
    full_teacher_alignment = (
        _teacher_alignment_metrics(
            full_score,
            teacher_scores,
            teacher_assignment,
            mask,
            rank_epsilon=rank_epsilon,
        )
        if teacher_alignment_enabled
        else None
    )
    contributions = decomposition["signed_contributions"]
    interventions: Dict[str, Any] = {}
    for name in order:
        contribution = _matrix(
            contributions[name],
            name=f"signed_contributions.{name}",
            shape=full_score.shape,
        )
        sign = signs[name]
        valid_contribution = contribution[mask]
        monotonicity_violations = int(
            ((valid_contribution * sign) < -1.0e-7).sum().item()
        )
        counterfactual_score = score_with_disabled_outcomes(
            decomposition, (name,)
        )
        counterfactual_assignment = solve_assignment(
            counterfactual_score,
            valid_mask=mask,
            maximize=True,
        )["assignments"]
        changed_rows = sorted(
            row
            for row in set(full_assignment).union(counterfactual_assignment)
            if full_assignment.get(row) != counterfactual_assignment.get(row)
        )
        full_team_score = _team_score(full_score, full_assignment)
        counterfactual_team_score = _team_score(
            counterfactual_score, counterfactual_assignment
        )
        reassigned_team_score_under_full_objective = _team_score(
            full_score, counterfactual_assignment
        )
        counterfactual_teacher_alignment = (
            _teacher_alignment_metrics(
                counterfactual_score,
                teacher_scores,
                teacher_assignment,
                mask,
                rank_epsilon=rank_epsilon,
            )
            if teacher_alignment_enabled
            else None
        )
        score_benefit = None
        if (
            full_teacher_alignment is not None
            and counterfactual_teacher_alignment is not None
        ):
            full_score_pair_acc = full_teacher_alignment["score_pair_acc"]
            counterfactual_score_pair_acc = counterfactual_teacher_alignment[
                "score_pair_acc"
            ]
            full_assignment_acc = full_teacher_alignment[
                "assignment_pair_acc"
            ]
            counterfactual_assignment_acc = counterfactual_teacher_alignment[
                "assignment_pair_acc"
            ]
            score_benefit = {
                "teacher_team_score_gain": float(
                    full_teacher_alignment["teacher_team_score"]
                    - counterfactual_teacher_alignment["teacher_team_score"]
                ),
                "score_pair_acc_delta": (
                    None
                    if full_score_pair_acc is None
                    or counterfactual_score_pair_acc is None
                    else float(
                        full_score_pair_acc - counterfactual_score_pair_acc
                    )
                ),
                "assignment_pair_acc_delta": (
                    None
                    if full_assignment_acc is None
                    or counterfactual_assignment_acc is None
                    else float(
                        full_assignment_acc - counterfactual_assignment_acc
                    )
                ),
                "full": full_teacher_alignment,
                "without_head": counterfactual_teacher_alignment,
            }
        interventions[name] = {
            "disabled_outcomes": [name],
            "assignment": dict(counterfactual_assignment),
            "assignment_changed": bool(changed_rows),
            "changed_robot_rows": changed_rows,
            "score_delta_max_abs": float(contribution.abs().max().item()),
            "score_delta_nonzero_cells": int(
                (contribution.abs() > 0.0).sum().item()
            ),
            "monotonicity_violations": monotonicity_violations,
            "counterfactual_team_score": counterfactual_team_score,
            "full_team_score": full_team_score,
            "assignment_externality_regret_under_full_score": max(
                full_team_score - reassigned_team_score_under_full_objective,
                0.0,
            ),
            "teacher_score_benefit": score_benefit,
        }
    return {
        "schema": "outcome_score_hungarian_interventions.v1",
        "intervention": "set_one_signed_contribution_to_zero",
        "full_assignment": dict(full_assignment),
        "full_score": full_score,
        "all_heads_changed_assignment": all(
            row["assignment_changed"] for row in interventions.values()
        ),
        "all_heads_monotonic": all(
            row["monotonicity_violations"] == 0
            for row in interventions.values()
        ),
        "teacher_alignment_enabled": teacher_alignment_enabled,
        "full_teacher_alignment": full_teacher_alignment,
        "interventions": interventions,
    }


COALITION_DIAGNOSTIC_SCHEMA = "outcome_score_coalition_diagnostic.v1"
COALITION_MAX_HEADS = 6


def _coalition_key(members: Sequence[str]) -> str:
    return "none" if not members else "+".join(sorted(members))


def _alignment_delta(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> Dict[str, Optional[float]]:
    """Return the three benefit metrics of coalition ``left`` minus ``right``."""

    def _acc_delta(field: str) -> Optional[float]:
        left_value = left.get(field)
        right_value = right.get(field)
        if left_value is None or right_value is None:
            return None
        return float(left_value) - float(right_value)

    return {
        "teacher_team_score_gain": float(
            left["teacher_team_score"] - right["teacher_team_score"]
        ),
        "score_pair_acc_delta": _acc_delta("score_pair_acc"),
        "assignment_pair_acc_delta": _acc_delta("assignment_pair_acc"),
    }


def communication_rule_substitute_score(
    decomposition: Mapping[str, Any],
    rule_matrix: Any,
    *,
    head_name: str = "communication_risk",
    reconstruction_tolerance: float = 1.0e-5,
) -> tuple[torch.Tensor, float]:
    """Exact score with the comm head value replaced by the analytic rule.

    The additive fusion computes ``signed = sign * gate_by_pair * clamp(value,
    0, 1)`` for probability-identity heads, so substituting the decision-time
    analytic rule value is pure algebra on stored tensors.  The stored full
    contribution is first re-derived from ``gate_by_pair`` and the stored head
    value; any mismatch above ``reconstruction_tolerance`` fails closed instead
    of silently reporting a wrong counterfactual.
    """

    order = _decomposition_order(decomposition)
    if head_name not in order:
        raise ValueError(f"decomposition has no head named {head_name!r}")
    if str(decomposition.get("decomposition_mode", "additive")) != "additive":
        raise ValueError(
            "analytic-rule substitution requires an additive decomposition"
        )
    signs = _decomposition_signs(decomposition, order)
    contributions = decomposition.get("signed_contributions")
    if not isinstance(contributions, Mapping):
        raise ValueError("decomposition has no signed_contributions mapping")
    stored = _matrix(
        contributions.get(head_name),
        name=f"signed_contributions.{head_name}",
    )
    gate_by_pair = decomposition.get("gate_by_pair")
    if gate_by_pair is None:
        raise ValueError(
            "analytic-rule substitution requires decomposition.gate_by_pair"
        )
    head_index = list(order).index(head_name)
    gate = (
        torch.as_tensor(gate_by_pair)
        .detach()
        .cpu()
        .to(dtype=torch.float32)[..., head_index]
    )
    if tuple(gate.shape) != tuple(stored.shape):
        raise ValueError("gate_by_pair does not match contribution shape")
    outcomes = decomposition.get("outcomes_for_score")
    if not isinstance(outcomes, Mapping) or head_name not in outcomes:
        raise ValueError(
            "analytic-rule substitution requires decomposition."
            f"outcomes_for_score[{head_name!r}]"
        )
    stored_value = _matrix(
        outcomes[head_name],
        name=f"outcomes_for_score.{head_name}",
        shape=stored.shape,
    )
    sign = signs[head_name]
    rebuilt = sign * gate * stored_value.clamp(0.0, 1.0)
    reconstruction_error = float((rebuilt - stored).abs().max().item())
    if reconstruction_error > float(reconstruction_tolerance):
        raise ValueError(
            "stored communication contribution does not match "
            "sign*gate*clamp(value): max abs error "
            f"{reconstruction_error:.3e}; refusing to substitute"
        )
    rule = _matrix(rule_matrix, name="analytic_rule", shape=stored.shape)
    if not bool(torch.isfinite(rule).all()):
        raise ValueError("analytic rule matrix must be finite")
    substituted_contribution = sign * gate * rule.clamp(0.0, 1.0)
    without_head = score_with_disabled_outcomes(decomposition, (head_name,))
    return without_head + substituted_contribution, reconstruction_error


def audit_hungarian_outcome_coalitions(
    decomposition: Mapping[str, Any],
    valid_mask: Any,
    *,
    teacher_scores: Any,
    teacher_assignment: Any,
    rank_epsilon: float = 0.05,
    analytic_substitutes: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Enumerate every head coalition and report exact decision estimands.

    This is a DIAGNOSTIC estimand family (never selection authority).  It
    answers what the per-head conditional LOO cannot: standalone value
    (``{h}`` vs ``none``), joint value (``all`` vs ``none``), exact Shapley
    attribution of the teacher team score, and -- when an analytic substitute
    matrix is supplied -- the no-head / analytic-rule-only / full three-state
    split that separates analytic value from learned surprise.

    Only additive decompositions are supported: conditioned ScoreHeads store
    exact single-head counterfactuals and cannot replay arbitrary subsets
    without model re-forwards.
    """

    if teacher_scores is None or teacher_assignment is None:
        raise ValueError(
            "coalition audit requires teacher supervision; skip the sample "
            "explicitly instead of calling without a teacher"
        )
    mode = str(decomposition.get("decomposition_mode", "additive"))
    if mode == "direct_leave_one_feature_out_recompute":
        raise ValueError(
            "conditioned ScoreHead decompositions store single-head "
            "counterfactuals only; coalition audit requires additive mode"
        )
    order = _decomposition_order(decomposition)
    if len(order) > COALITION_MAX_HEADS:
        raise ValueError(
            f"coalition audit supports at most {COALITION_MAX_HEADS} heads"
        )
    mask = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)

    alignments: Dict[str, Dict[str, Any]] = {}
    team_scores: Dict[frozenset, float] = {}
    for bits in range(2 ** len(order)):
        members = frozenset(
            name
            for position, name in enumerate(order)
            if bits & (1 << position)
        )
        disabled = tuple(name for name in order if name not in members)
        score = score_with_disabled_outcomes(decomposition, disabled)
        alignment = _teacher_alignment_metrics(
            score,
            teacher_scores,
            teacher_assignment,
            mask,
            rank_epsilon=rank_epsilon,
        )
        alignments[_coalition_key(members)] = alignment
        team_scores[members] = float(alignment["teacher_team_score"])

    full_members = frozenset(order)
    empty = frozenset()
    head_count = len(order)
    factorial = math.factorial
    shapley: Dict[str, float] = {}
    for name in order:
        others = [other for other in order if other != name]
        total = 0.0
        for bits in range(2 ** len(others)):
            subset = frozenset(
                other
                for position, other in enumerate(others)
                if bits & (1 << position)
            )
            weight = (
                factorial(len(subset))
                * factorial(head_count - len(subset) - 1)
                / factorial(head_count)
            )
            total += weight * (
                team_scores[subset | {name}] - team_scores[subset]
            )
        shapley[name] = float(total)
    shapley_efficiency_error = abs(
        sum(shapley.values())
        - (team_scores[full_members] - team_scores[empty])
    )

    heads: Dict[str, Any] = {}
    for name in order:
        heads[name] = {
            "standalone": _alignment_delta(
                alignments[_coalition_key([name])], alignments["none"]
            ),
            "conditional_loo": _alignment_delta(
                alignments[_coalition_key(full_members)],
                alignments[
                    _coalition_key(
                        [other for other in order if other != name]
                    )
                ],
            ),
            "shapley_teacher_team_score": shapley[name],
        }

    three_state: Dict[str, Any] = {}
    for name, rule_matrix in dict(analytic_substitutes or {}).items():
        substituted_score, reconstruction_error = (
            communication_rule_substitute_score(
                decomposition, rule_matrix, head_name=str(name)
            )
        )
        rule_alignment = _teacher_alignment_metrics(
            substituted_score,
            teacher_scores,
            teacher_assignment,
            mask,
            rank_epsilon=rank_epsilon,
        )
        without = alignments[
            _coalition_key(
                [other for other in order if other != str(name)]
            )
        ]
        full_alignment = alignments[_coalition_key(full_members)]
        three_state[str(name)] = {
            "reconstruction_max_abs_error": reconstruction_error,
            "analytic_rule_vs_none": _alignment_delta(
                rule_alignment, without
            ),
            "full_vs_analytic_rule": _alignment_delta(
                full_alignment, rule_alignment
            ),
            "full_vs_none": _alignment_delta(full_alignment, without),
        }

    return {
        "schema": COALITION_DIAGNOSTIC_SCHEMA,
        "selection_authority": False,
        "outcome_order": list(order),
        "coalition_teacher_team_scores": {
            _coalition_key(members): score
            for members, score in sorted(
                team_scores.items(), key=lambda row: _coalition_key(row[0])
            )
        },
        "heads": heads,
        "joint_all_heads_vs_none": _alignment_delta(
            alignments[_coalition_key(full_members)], alignments["none"]
        ),
        "shapley_efficiency_max_abs_error": float(shapley_efficiency_error),
        "analytic_substitution": three_state,
    }


__all__ = [
    "COALITION_DIAGNOSTIC_SCHEMA",
    "CONSEQUENCE_INTERVENTION_REPORT_SCHEMA",
    "OUTCOME_DECODER_CONTRACT_SCHEMA",
    "OUTCOME_INTERVENTION_REPORT_SCHEMA",
    "OUTCOME_SCORE_BENEFIT_GATE_SCHEMA",
    "OUTCOME_SCORE_BENEFIT_METRICS",
    "OUTCOME_SCORE_BENEFIT_MINIMUMS",
    "audit_hungarian_outcome_coalitions",
    "audit_hungarian_outcome_interventions",
    "bare_hungarian_decoder_contract",
    "communication_rule_substitute_score",
    "score_with_disabled_outcomes",
    "validate_bare_hungarian_decoder_contract",
]
