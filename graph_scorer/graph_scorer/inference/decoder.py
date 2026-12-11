"""Deployment-style assignment decoding for rollout and collection.

The scorer model emits an instantaneous robot-frontier score matrix.  This
module owns the extra deployment logic that turns those scores into stable
assignments, so evaluation and DAgger collection cannot silently diverge.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from graph_scorer.assignment import solve_assignment
from graph_scorer.inference.consequence_rerank import (
    consequence_rank_utility,
    row_midrank_desirability,
)
from graph_scorer.switch_advantage import (
    SWITCH_ADVANTAGE_REPLAN_BILLING,
    SWITCH_ADVANTAGE_TARGET_NAME,
)
from graph_scorer.switch_public_identity import (
    EXPLICIT_KEEP_MATCH_CONTRACT,
    EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT,
    PublicKeepIdentity,
    validate_public_keep_identity,
)


XY = Tuple[float, float]

logger = logging.getLogger(__name__)
_warned_headless_no_penalty = False


def _guard_learned_head(
    *,
    head: Any,
    output_key: str,
    aux_predictions: Optional[Mapping[str, Any]],
    aux_contract: Optional[Mapping[str, Any]],
    allow_untrained_heads: bool,
    context: str,
) -> None:
    if allow_untrained_heads:
        return
    if not aux_predictions or aux_predictions.get(output_key) is None:
        raise ValueError(
            f"{context} requires aux output '{output_key}', but it is missing; "
            "enable the head or set allow_untrained_heads=True for a legacy no-op"
        )
    if aux_contract is not None:
        trained = aux_contract.get("trained_heads")
        acceptable = (
            {str(name) for name in head}
            if isinstance(head, (list, tuple, set, frozenset))
            else {str(head)}
        )
        if trained is not None and acceptable.isdisjoint(set(str(name) for name in trained)):
            raise ValueError(
                f"{context} requires one of trained aux heads {sorted(acceptable)}, but checkpoint aux_contract "
                "does not list it in trained_heads; set allow_untrained_heads=True only "
                "for an intentional legacy experiment"
            )


def locked_target_xy_and_steps(history: Mapping[str, Any], robot_idx: int) -> Tuple[Optional[XY], int]:
    """Return the latest locked target and dwell length from a history batch."""

    history_mask = history.get("history_mask")
    target_xy = history.get("history_target_xy")
    target_present = history.get("history_target_present")
    target_changed = history.get("history_target_changed")
    if history_mask is None or target_xy is None or target_present is None:
        return None, 0

    history_mask = torch.as_tensor(history_mask).to(dtype=torch.bool).cpu()
    target_xy = torch.as_tensor(target_xy).cpu()
    target_present = torch.as_tensor(target_present).to(dtype=torch.bool).cpu()
    valid_steps = torch.where(history_mask[robot_idx])[0]
    if valid_steps.numel() == 0:
        return None, 0

    last_idx = int(valid_steps[-1].item())
    locked_xy = None
    if bool(target_present[robot_idx, last_idx].item()):
        xy = target_xy[robot_idx, last_idx, :2].tolist()
        locked_xy = (float(xy[0]), float(xy[1]))

    steps_since = 0
    if target_changed is not None:
        target_changed = torch.as_tensor(target_changed).to(dtype=torch.bool).cpu()
        switched_positions = torch.where(target_changed[robot_idx, valid_steps])[0]
        if switched_positions.numel() > 0:
            last_switch_pos = int(switched_positions[-1].item())
            steps_since = int(valid_steps.numel() - 1 - last_switch_pos)
        else:
            steps_since = int(valid_steps.numel() - 1)
    return locked_xy, max(0, steps_since)


def _coerce_xy(value: Any) -> Optional[XY]:
    """Best-effort (x, y) extraction from tensors/arrays/sequences/objects."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        flat = value.flatten()
        if flat.size >= 2:
            return float(flat[0]), float(flat[1])
        return None
    if isinstance(value, (list, tuple)):
        if len(value) < 2:
            return None
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    x = getattr(value, "x", None)
    y = getattr(value, "y", None)
    if x is not None and y is not None:
        try:
            return float(x), float(y)
        except (TypeError, ValueError):
            return None
    return None


def _frontier_xy(frontier_or_xy: Any) -> Optional[XY]:
    if frontier_or_xy is None:
        return None
    if isinstance(frontier_or_xy, dict):
        return _coerce_xy(frontier_or_xy.get("centroid", frontier_or_xy.get("xy")))
    centroid = getattr(frontier_or_xy, "centroid", None)
    if centroid is not None:
        return _coerce_xy(centroid)
    # Raw coordinate rows: list/tuple/np.ndarray/torch.Tensor.
    return _coerce_xy(frontier_or_xy)


def same_as_locked_mask(
    frontiers_or_xys: Sequence[Any],
    locked_xy: Optional[XY],
    *,
    tolerance_m: float = 1.5,
) -> np.ndarray:
    """Mark frontier columns whose spatial anchor matches the current target."""

    mask = np.zeros((len(frontiers_or_xys),), dtype=np.float32)
    if locked_xy is None:
        return mask
    lx, ly = float(locked_xy[0]), float(locked_xy[1])
    for idx, item in enumerate(frontiers_or_xys):
        xy = _frontier_xy(item)
        if xy is None:
            continue
        if ((lx - xy[0]) ** 2 + (ly - xy[1]) ** 2) ** 0.5 <= float(tolerance_m):
            mask[idx] = 1.0
    return mask


def apply_comm_penalty(
    effective_scores: torch.Tensor,
    aux_predictions: Optional[Mapping[str, Any]],
    beta: float,
    *,
    aux_contract: Optional[Mapping[str, Any]] = None,
    allow_untrained_heads: bool = False,
) -> torch.Tensor:
    """Apply score' = score - beta * comm_risk_pred in-place and return it."""

    if float(beta) <= 0.0:
        return effective_scores
    _guard_learned_head(
        head=("comm", "comm_residual"),
        output_key="comm_risk",
        aux_predictions=aux_predictions,
        aux_contract=aux_contract,
        allow_untrained_heads=allow_untrained_heads,
        context="communication penalty",
    )
    if not aux_predictions:
        return effective_scores
    comm_pred = aux_predictions.get("comm_risk")
    if comm_pred is None:
        return effective_scores
    comm = torch.as_tensor(comm_pred).detach().cpu().to(dtype=torch.float32)
    m = min(comm.shape[1], effective_scores.shape[1])
    effective_scores[:, :m] = effective_scores[:, :m] - float(beta) * comm[:, :m]
    return effective_scores


def _switch_penalty_matrix(
    *,
    aux_predictions: Optional[Mapping[str, Any]],
    mode: str,
    const: float,
    shape: tuple[int, int],
    head_transform: str = "sigmoid",
) -> Optional[torch.Tensor]:
    if head_transform not in ("sigmoid", "relu"):
        raise ValueError(
            f"unknown switch penalty head_transform {head_transform!r} "
            "(expected 'sigmoid' or 'relu')"
        )
    if mode == "const":
        return torch.full(shape, float(const), dtype=torch.float32)
    switch_pred = None if not aux_predictions else aux_predictions.get("switch_regret")
    if switch_pred is None:
        return None
    raw = torch.as_tensor(switch_pred).detach().cpu().to(dtype=torch.float32)
    if head_transform == "relu":
        # SwitchRegretHead is a SmoothL1 REGRESSION on regret labels in
        # teacher-score units (~0..2), not a classifier logit. relu keeps the
        # cost linear in predicted regret and makes zero/negative predicted
        # regret genuinely free to switch away from.
        return torch.relu(raw)
    # Legacy default: sigmoid squashes the regression output to (0, 1), so a
    # zero-regret prediction still costs 0.5 * alpha (kept for bit-exactness).
    return torch.sigmoid(raw)


def _validated_switch_advantage(
    *,
    aux_predictions: Optional[Mapping[str, Any]],
    aux_contract: Optional[Mapping[str, Any]],
    shape: tuple[int, int],
) -> tuple[torch.Tensor, float]:
    """Require a trained, semantically compatible normalized signed head."""

    if aux_contract is None:
        raise ValueError(
            "switch-advantage decoding requires checkpoint aux_contract metadata"
        )
    trained = set(str(name) for name in (aux_contract.get("trained_heads") or ()))
    if "switch_advantage" not in trained:
        raise ValueError(
            "switch-advantage decoding requires aux_contract.trained_heads to include "
            "'switch_advantage'"
        )
    if not aux_predictions or aux_predictions.get("switch_advantage") is None:
        raise ValueError(
            "switch-advantage decoding requires aux output 'switch_advantage'"
        )
    head_contracts = aux_contract.get("head_contracts") or {}
    metadata = head_contracts.get("switch_advantage")
    if not isinstance(metadata, Mapping):
        raise ValueError(
            "switch-advantage decoding requires aux_contract.head_contracts.switch_advantage"
        )
    expected = {
        "target_name": SWITCH_ADVANTAGE_TARGET_NAME,
        "signed": True,
        "mean_shift": 0.0,
        "margin_excluded": True,
        "replan_cost_billing": SWITCH_ADVANTAGE_REPLAN_BILLING,
    }
    mismatches = {
        key: metadata.get(key)
        for key, expected_value in expected.items()
        if metadata.get(key) != expected_value
    }
    if mismatches:
        raise ValueError(
            "incompatible switch-advantage aux_contract semantics: "
            f"{mismatches}"
        )
    scale = float(metadata.get("scale", 0.0))
    if scale <= 0.0:
        raise ValueError("switch-advantage aux_contract scale must be > 0")
    normalized = torch.as_tensor(aux_predictions["switch_advantage"]).detach().cpu().to(
        dtype=torch.float32
    )
    if normalized.dim() != 2 or tuple(normalized.shape) != tuple(shape):
        raise ValueError(
            "switch_advantage output must have the same [num_robots, num_frontiers] "
            f"shape as scores; got {tuple(normalized.shape)} vs {shape}"
        )
    return normalized, scale


def assemble_decision_scores(
    active_scores: Any,
    active_valid_mask: Any,
    private_scores: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble owner-only private columns into ``[N,M+N]``.

    Private scores are learned values in the same scale as active scores; a
    fixed dummy zero is intentionally rejected by contract at the model/data
    level rather than injected here.  Cross-private cells remain masked and
    non-finite, while :func:`solve_assignment` converts them to finite costs
    immediately before SciPy.
    """

    active = torch.as_tensor(active_scores).detach().cpu().to(torch.float32)
    active_mask = torch.as_tensor(active_valid_mask).detach().cpu().to(torch.bool)
    if active.dim() != 2 or active_mask.shape != active.shape:
        raise ValueError("active_scores and active_valid_mask must share shape [N,M]")
    private = torch.as_tensor(private_scores).detach().cpu().to(torch.float32)
    if private.dim() == 2 and private.shape[1] == 1:
        private = private[:, 0]
    if private.dim() != 1 or private.shape[0] != active.shape[0]:
        raise ValueError("private_scores must have shape [N] or [N,1]")
    if not bool(torch.isfinite(private).all()):
        raise ValueError("private_scores must be finite")
    num_robots = int(active.shape[0])
    private_matrix = torch.full(
        (num_robots, num_robots), float("-inf"), dtype=active.dtype
    )
    private_mask = torch.eye(num_robots, dtype=torch.bool)
    robot_index = torch.arange(num_robots)
    private_matrix[robot_index, robot_index] = private
    return (
        torch.cat((active, private_matrix), dim=1),
        torch.cat((active_mask, private_mask), dim=1),
    )


def _best_hungarian_assignment_with_active(
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    active_column_count: int,
) -> Dict[int, int]:
    """Return the exact best matching constrained to contain an active edge."""

    num_robots = int(scores.shape[0])
    finite_active = (
        valid_mask[:, :active_column_count]
        & torch.isfinite(scores[:, :active_column_count])
    )
    best_assignment: Optional[Dict[int, int]] = None
    best_total = float("-inf")
    all_columns = list(range(int(scores.shape[1])))
    for forced_row, forced_column in torch.nonzero(
        finite_active, as_tuple=False
    ).tolist():
        remaining_rows = [row for row in range(num_robots) if row != forced_row]
        remaining_columns = [
            column for column in all_columns if column != forced_column
        ]
        candidate = {int(forced_row): int(forced_column)}
        if remaining_rows:
            sub_result = solve_assignment(
                scores[remaining_rows][:, remaining_columns],
                valid_mask=valid_mask[remaining_rows][:, remaining_columns],
                maximize=True,
            )["assignments"]
            if len(sub_result) != len(remaining_rows):
                continue
            candidate.update(
                {
                    remaining_rows[int(row)]: remaining_columns[int(column)]
                    for row, column in sub_result.items()
                }
            )
        candidate_total = sum(
            float(scores[row, column].item())
            for row, column in candidate.items()
        )
        if candidate_total > best_total:
            best_total = candidate_total
            best_assignment = candidate
    if best_assignment is None:
        raise RuntimeError(
            "all-NOOP liveness guard could not construct an active matching"
        )
    return best_assignment


def _replace_cheapest_private_with_active(
    assignments: Mapping[int, int],
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    active_column_count: int,
) -> Dict[int, int]:
    """Make the minimum-loss single-row active replacement for independent decode."""

    best_key: Optional[Tuple[float, int, int]] = None
    for robot_idx in range(int(scores.shape[0])):
        valid_active = torch.nonzero(
            valid_mask[robot_idx, :active_column_count]
            & torch.isfinite(scores[robot_idx, :active_column_count]),
            as_tuple=False,
        ).flatten()
        if valid_active.numel() == 0:
            continue
        active_values = scores[robot_idx, valid_active]
        active_column = int(
            valid_active[int(torch.argmax(active_values).item())].item()
        )
        private_column = int(assignments[robot_idx])
        loss = float(
            scores[robot_idx, private_column].item()
            - scores[robot_idx, active_column].item()
        )
        key = (loss, robot_idx, active_column)
        if best_key is None or key < best_key:
            best_key = key
    if best_key is None:
        raise RuntimeError(
            "all-NOOP liveness guard could not find a valid active replacement"
        )
    _, robot_idx, active_column = best_key
    guarded = {int(row): int(column) for row, column in assignments.items()}
    guarded[int(robot_idx)] = int(active_column)
    return guarded


def decode_assignment(
    scores: Any,
    valid_mask: Any,
    *,
    robot_names: Sequence[str],
    frontier_xys: Sequence[Any],
    assignment_decode: str = "hungarian",
    history: Optional[Mapping[str, Any]] = None,
    aux_predictions: Optional[Mapping[str, Any]] = None,
    switch_penalty_alpha: float = 0.0,
    switch_penalty_warmup_steps: int = 0,
    switch_penalty_mode: str = "head",
    switch_penalty_const: float = 0.15,
    switch_penalty_head_transform: str = "sigmoid",
    switch_advantage_enabled: bool = False,
    switch_advantage_margin: float = 0.0,
    switch_match_tolerance_m: float = 1.5,
    comm_penalty_beta: float = 0.0,
    consequence_rerank_weight: float = 0.0,
    consequence_rerank_score_weight: float = 1.0,
    consequence_rerank_mode: str = "borda",
    consequence_rerank_head_weights: Optional[Mapping[str, float]] = None,
    aux_contract: Optional[Mapping[str, Any]] = None,
    allow_untrained_heads: bool = False,
    private_scores: Any = None,
    private_column_semantic: Optional[Sequence[str]] = None,
    prevent_all_noop_livelock: bool = False,
    public_keep_identity: Optional[PublicKeepIdentity] = None,
    physical_switch_keep_match_contract: Optional[str] = None,
    physical_switch_public_keep_input_contract: Optional[str] = None,
) -> Dict[str, Any]:
    """Decode scorer scores with joint or independent assignment.

    The hysteresis term penalizes columns that do *not* match the robot's current
    locked target.  Matching is spatial, not frontier-id based, because frontier
    ids can disappear or be rebuilt across mapping updates.  All-NOOP livelock
    prevention is legacy-off and can be enabled explicitly or by the checkpoint
    aux-contract policy ``force_at_least_one_active``.
    """

    assignment_decode = str(assignment_decode)
    if assignment_decode not in {"hungarian", "independent"}:
        raise ValueError(
            "assignment_decode must be 'hungarian' or 'independent'"
        )
    contract_liveness_policy = (
        None
        if aux_contract is None
        else aux_contract.get("all_noop_liveness_policy")
    )
    if contract_liveness_policy is not None:
        contract_liveness_policy = str(contract_liveness_policy)
        if contract_liveness_policy not in {
            "allow",
            "force_at_least_one_active",
        }:
            raise ValueError(
                "aux_contract.all_noop_liveness_policy must be "
                "'allow' or 'force_at_least_one_active'"
            )
    prevent_all_noop_livelock_configured = bool(
        prevent_all_noop_livelock
        or contract_liveness_policy == "force_at_least_one_active"
    )

    score_tensor = torch.as_tensor(scores).detach().cpu().to(dtype=torch.float32)
    if score_tensor.dim() != 2:
        raise ValueError("scores must have shape [num_robots, num_frontiers]")
    effective_scores = score_tensor.clone()
    mask_tensor = torch.as_tensor(valid_mask).detach().cpu().to(dtype=torch.bool)
    if tuple(mask_tensor.shape) != tuple(effective_scores.shape):
        raise ValueError("valid_mask must have the same shape as scores")

    num_robots, num_frontiers = int(effective_scores.shape[0]), int(effective_scores.shape[1])
    head_contract = {}
    if isinstance(aux_contract, Mapping):
        head_contracts = aux_contract.get("head_contracts")
        if isinstance(head_contracts, Mapping) and isinstance(
            head_contracts.get("physical_switch"), Mapping
        ):
            head_contract = dict(head_contracts["physical_switch"])
        elif isinstance(aux_contract.get("physical_switch"), Mapping):
            head_contract = dict(aux_contract["physical_switch"])
    keep_contract = str(
        physical_switch_keep_match_contract
        or head_contract.get("keep_match_contract")
        or "legacy_all_within_tolerance_v1"
    )
    input_contract = str(
        physical_switch_public_keep_input_contract
        or head_contract.get("public_keep_input_contract")
        or "legacy_geometry_recompute_v0"
    )
    explicit_match = keep_contract == EXPLICIT_KEEP_MATCH_CONTRACT
    explicit_input = input_contract == EXPLICIT_PUBLIC_KEEP_INPUT_CONTRACT
    if explicit_match != explicit_input:
        raise ValueError(
            "decoder Physical Switch identity contracts are inconsistent"
        )
    explicit_identity = explicit_match and explicit_input
    normalized_public_identity = None
    if explicit_identity:
        if public_keep_identity is None:
            raise ValueError(
                "explicit Physical Switch decoder requires public_keep_identity"
            )
        normalized_public_identity = validate_public_keep_identity(
            public_keep_identity,
            action_mask=mask_tensor,
            expected_shape=(num_robots, num_frontiers),
        )
        if not aux_predictions:
            raise ValueError(
                "explicit Physical Switch decoder requires model identity echo"
            )
        echo_fields = {
            "public_keep_index": normalized_public_identity.public_keep_index,
            "public_same_mask": normalized_public_identity.public_same_mask,
            "locked_target_present": normalized_public_identity.locked_target_present,
            "physical_switch_action_mask": normalized_public_identity.action_mask,
        }
        for key, expected in echo_fields.items():
            raw_echo = aux_predictions.get(key)
            if raw_echo is None or not torch.equal(
                torch.as_tensor(raw_echo).detach().cpu().to(dtype=expected.dtype),
                expected,
            ):
                raise ValueError(
                    f"explicit Physical Switch decoder identity echo mismatch: {key}"
                )
        if aux_predictions.get("public_keep_input_contract") != input_contract:
            raise ValueError("decoder public KEEP input contract echo mismatch")
        if aux_predictions.get("physical_switch_keep_match_contract") != keep_contract:
            raise ValueError("decoder keep-match contract echo mismatch")
        if aux_predictions.get("public_keep_identity_schema") != (
            normalized_public_identity.schema
        ):
            raise ValueError("decoder public KEEP identity schema echo mismatch")
        if dict(aux_predictions.get("public_keep_identity_provenance") or {}) != dict(
            normalized_public_identity.provenance
        ):
            raise ValueError("decoder public KEEP identity provenance echo mismatch")
    elif public_keep_identity is not None:
        raise ValueError(
            "public_keep_identity was supplied to a legacy decoder contract"
        )
    switch_advantage_normalized = None
    switch_advantage_scale = None
    if bool(switch_advantage_enabled):
        switch_advantage_normalized, switch_advantage_scale = _validated_switch_advantage(
            aux_predictions=aux_predictions,
            aux_contract=aux_contract,
            shape=(num_robots, num_frontiers),
        )
        # The head predicts A / scale.  Convert back to teacher-score units and
        # apply exactly ReLU(margin - A); no sigmoid is used on this path.
        switch_cost = torch.relu(
            float(switch_advantage_margin)
            - switch_advantage_normalized * float(switch_advantage_scale)
        )
    else:
        if str(switch_penalty_mode) == "head" and float(switch_penalty_alpha) > 0.0:
            _guard_learned_head(
                head="switch",
                output_key="switch_regret",
                aux_predictions=aux_predictions,
                aux_contract=aux_contract,
                allow_untrained_heads=allow_untrained_heads,
                context="learned switch/hysteresis penalty",
            )
        switch_cost = _switch_penalty_matrix(
            aux_predictions=aux_predictions,
            mode=str(switch_penalty_mode),
            const=float(switch_penalty_const),
            shape=(num_robots, num_frontiers),
            head_transform=str(switch_penalty_head_transform),
        )
    switch_head_available = bool(aux_predictions) and aux_predictions.get("switch_regret") is not None
    if (
        not bool(switch_advantage_enabled)
        and switch_cost is None
        and str(switch_penalty_mode) == "head"
        and float(switch_penalty_alpha) > 0.0
    ):
        # Head-less checkpoint + mode=head is otherwise a SILENT no-op:
        # hysteresis quietly degrades to bare Hungarian at any alpha.
        global _warned_headless_no_penalty
        if not _warned_headless_no_penalty:
            _warned_headless_no_penalty = True
            logger.warning(
                "decode_assignment: switch_penalty_mode='head' with alpha=%.3g but the model "
                "emitted no switch_regret head; NO hysteresis will be applied (bare Hungarian). "
                "Use switch_penalty_mode='const' for head-less checkpoints.",
                float(switch_penalty_alpha),
            )
    switch_penalty_applied = False
    if (
        switch_cost is not None
        and (history is not None or explicit_identity)
        and float(switch_penalty_alpha) > 0.0
        and num_frontiers > 0
    ):
        switch_penalty_applied = True
        frontier_refs = list(frontier_xys)[:num_frontiers]
        for ridx, _robot_name in enumerate(robot_names[:num_robots]):
            locked_xy, steps_since = locked_target_xy_and_steps(
                history or {}, ridx
            )
            if explicit_identity:
                assert normalized_public_identity is not None
                if not bool(
                    normalized_public_identity.locked_target_present[ridx]
                ) or steps_since < int(switch_penalty_warmup_steps):
                    continue
                # The exact decision-layer mask is authoritative.  Do not
                # re-read frontier coordinates or invoke fuzzy geometry.
                same_mask = normalized_public_identity.public_same_mask[
                    ridx
                ].to(dtype=torch.float32)
            else:
                if locked_xy is None or steps_since < int(switch_penalty_warmup_steps):
                    continue
                same_mask = torch.from_numpy(
                    same_as_locked_mask(frontier_refs, locked_xy, tolerance_m=float(switch_match_tolerance_m))
                ).to(dtype=torch.float32)
            width = min(int(same_mask.numel()), num_frontiers)
            switch_required = 1.0 - same_mask[:width]
            effective_scores[ridx, :width] = (
                effective_scores[ridx, :width]
                - float(switch_penalty_alpha) * switch_cost[ridx, :width] * switch_required
            )

    effective_scores = apply_comm_penalty(
        effective_scores,
        aux_predictions,
        comm_penalty_beta,
        aux_contract=aux_contract,
        allow_untrained_heads=allow_untrained_heads,
    )
    consequence_rerank_applied = float(consequence_rerank_weight) > 0.0
    consequence_rerank_report = None
    if consequence_rerank_applied:
        if float(consequence_rerank_score_weight) < 0.0:
            raise ValueError("consequence_rerank_score_weight must be nonnegative")
        score_rank = row_midrank_desirability(
            effective_scores,
            mask_tensor,
            higher_is_better=True,
        )
        consequence_rerank_report = consequence_rank_utility(
            mask_tensor,
            aux_predictions,
            aux_contract,
            mode=str(consequence_rerank_mode),
            head_weights=consequence_rerank_head_weights,
        )
        effective_scores = (
            float(consequence_rerank_score_weight) * score_rank
            + float(consequence_rerank_weight)
            * consequence_rerank_report["utility"]
        )
    active_effective_scores = effective_scores.clone()
    active_mask_tensor = mask_tensor.clone()
    private_semantics: list[str] = []
    if private_scores is not None:
        effective_scores, mask_tensor = assemble_decision_scores(
            active_effective_scores,
            active_mask_tensor,
            private_scores,
        )
        if private_column_semantic is None:
            for ridx in range(num_robots):
                locked_xy, _ = locked_target_xy_and_steps(history or {}, ridx)
                private_semantics.append("KEEP" if locked_xy is not None else "NOOP")
        else:
            private_semantics = [
                str(value).upper() for value in private_column_semantic
            ]
            if len(private_semantics) != num_robots or any(
                value not in {"KEEP", "NOOP"} for value in private_semantics
            ):
                raise ValueError(
                    "private_column_semantic must contain one KEEP|NOOP value per robot"
                )
    if assignment_decode == "hungarian":
        assignments = solve_assignment(
            effective_scores,
            valid_mask=mask_tensor,
            maximize=True,
        )["assignments"]
    else:
        assignments = {}
        finite_valid = mask_tensor & torch.isfinite(effective_scores)
        for ridx in range(num_robots):
            valid_frontiers = torch.nonzero(
                finite_valid[ridx], as_tuple=False
            ).flatten()
            if valid_frontiers.numel() == 0:
                continue
            row_scores = effective_scores[ridx, valid_frontiers]
            best_offset = int(torch.argmax(row_scores).item())
            assignments[ridx] = int(valid_frontiers[best_offset].item())

    prevent_all_noop_livelock_applied = False
    finite_active_exists = bool(
        (
            active_mask_tensor
            & torch.isfinite(active_effective_scores)
        ).any()
    )
    decoded_all_owner_private_noop = bool(
        private_scores is not None
        and num_robots > 0
        and len(private_semantics) == num_robots
        and all(semantic == "NOOP" for semantic in private_semantics)
        and all(
            int(assignments.get(robot_idx, -1))
            == num_frontiers + robot_idx
            for robot_idx in range(num_robots)
        )
    )
    if (
        prevent_all_noop_livelock_configured
        and num_frontiers > 0
        and finite_active_exists
        and decoded_all_owner_private_noop
    ):
        if assignment_decode == "hungarian":
            assignments = _best_hungarian_assignment_with_active(
                effective_scores,
                mask_tensor,
                active_column_count=num_frontiers,
            )
        else:
            assignments = _replace_cheapest_private_with_active(
                assignments,
                effective_scores,
                mask_tensor,
                active_column_count=num_frontiers,
            )
        prevent_all_noop_livelock_applied = True

    chosen_scores: Dict[str, float] = {}
    chosen_switch: Dict[str, float] = {}
    active_assignments: Dict[int, int] = {}
    private_assignments: Dict[int, str] = {}
    execution_targets: Dict[str, Optional[XY]] = {}
    raw_switch = None if not aux_predictions else aux_predictions.get("switch_regret")
    raw_switch_cpu = None if raw_switch is None else torch.as_tensor(raw_switch).detach().cpu()
    for ridx, robot_name in enumerate(robot_names[:num_robots]):
        frontier_idx = int(assignments.get(ridx, -1))
        if frontier_idx < 0:
            execution_targets[str(robot_name)] = None
            continue
        chosen_scores[str(robot_name)] = float(effective_scores[ridx, frontier_idx].item())
        if frontier_idx < num_frontiers:
            active_assignments[ridx] = frontier_idx
            execution_targets[str(robot_name)] = (
                _frontier_xy(frontier_xys[frontier_idx])
                if frontier_idx < len(frontier_xys)
                else None
            )
        else:
            owner = frontier_idx - num_frontiers
            if owner != ridx:
                raise RuntimeError("decoder returned a cross-owner private column")
            semantic = private_semantics[ridx]
            private_assignments[ridx] = semantic
            if semantic == "KEEP":
                locked_xy, _ = locked_target_xy_and_steps(history or {}, ridx)
                if locked_xy is None:
                    raise ValueError(
                        f"robot {ridx} private semantic is KEEP but no locked target exists"
                    )
                execution_targets[str(robot_name)] = locked_xy
            else:
                execution_targets[str(robot_name)] = None
        if raw_switch_cpu is not None and ridx < raw_switch_cpu.shape[0] and frontier_idx < min(num_frontiers, raw_switch_cpu.shape[1]):
            chosen_switch[str(robot_name)] = float(raw_switch_cpu[ridx, frontier_idx].item())

    result = {
        "assignments": assignments,
        "assignment_decode": assignment_decode,
        "effective_scores": effective_scores,
        "active_effective_scores": active_effective_scores,
        "decision_valid_mask": mask_tensor,
        "active_assignments": active_assignments,
        "private_assignments": private_assignments,
        "private_column_semantic": private_semantics,
        "execution_targets": execution_targets,
        "chosen_scores": chosen_scores,
        "chosen_switch": chosen_switch,
        # Observability: whether the hysteresis branch actually ran, and
        # whether the model even had a switch_regret head. Lets eval JSONs
        # record the *effective* penalty configuration instead of the nominal one.
        "switch_penalty_applied": switch_penalty_applied,
        "switch_head_available": switch_head_available,
        "consequence_rerank_applied": consequence_rerank_applied,
        "prevent_all_noop_livelock_configured": (
            prevent_all_noop_livelock_configured
        ),
        "prevent_all_noop_livelock_applied": (
            prevent_all_noop_livelock_applied
        ),
    }
    if consequence_rerank_report is not None:
        result.update(
            {
                "consequence_rerank_mode": consequence_rerank_report["mode"],
                "consequence_rerank_weight": float(consequence_rerank_weight),
                "consequence_rerank_score_weight": float(
                    consequence_rerank_score_weight
                ),
                "consequence_rerank_head_weights": consequence_rerank_report[
                    "head_weights"
                ],
                "consequence_rerank_utility": consequence_rerank_report["utility"],
            }
        )
    if bool(switch_advantage_enabled):
        result.update(
            {
                "switch_advantage_head_available": True,
                "switch_advantage_scale": float(switch_advantage_scale),
                "switch_advantage_margin": float(switch_advantage_margin),
            }
        )
    if normalized_public_identity is not None:
        result.update(
            {
                "public_keep_index": normalized_public_identity.public_keep_index,
                "public_same_mask": normalized_public_identity.public_same_mask,
                "locked_target_present": normalized_public_identity.locked_target_present,
                "public_keep_input_contract": input_contract,
                "physical_switch_keep_match_contract": keep_contract,
                "public_keep_identity_schema": normalized_public_identity.schema,
                "public_keep_identity_provenance": dict(
                    normalized_public_identity.provenance
                ),
            }
        )
    return result
