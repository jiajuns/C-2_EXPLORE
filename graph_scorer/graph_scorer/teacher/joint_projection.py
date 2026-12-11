"""Pure exact-joint projection utilities for corrected O3b.

This module deliberately has no simulator dependency.  A collector records a
complete joint action/return table and this module is the single authority for
recomputing max-marginals, force-out marginals, advantages, canonical best
actions, support masks and projection regret.

Decision columns follow the frozen ``[N, M + N]`` contract:

* columns ``0 .. M-1`` are shared active frontier columns;
* column ``M+i`` is private to robot ``i`` and means KEEP or NOOP;
* every legal action chooses exactly one column for every robot;
* public columns and non-null physical target identifiers are unique inside an
  action.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Optional, Sequence

import torch


PRIVATE_KEEP = "KEEP"
PRIVATE_NOOP = "NOOP"
PRIVATE_SEMANTICS = frozenset({PRIVATE_KEEP, PRIVATE_NOOP})
PRIVATE_KEEP_HANDOFF_PROTOCOL = "owner_row_only_public_handoff.v1"


def _as_bool_matrix(value: Any, *, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.bool).detach().cpu()
    if tensor.dim() != 2:
        raise ValueError(f"{name} must have shape [N,K]")
    return tensor


def _as_action_table(value: Any, *, num_robots: int) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.long).detach().cpu()
    if tensor.dim() != 2 or int(tensor.shape[1]) != int(num_robots):
        raise ValueError(
            "joint_action_columns must have shape [A,N] with "
            f"N={num_robots}, got {tuple(tensor.shape)}"
        )
    return tensor


def build_score_valid_mask(active_mask: Any) -> torch.Tensor:
    """Append one owner-only private column per robot."""

    active = _as_bool_matrix(active_mask, name="active_mask")
    num_robots = int(active.shape[0])
    private = torch.eye(num_robots, dtype=torch.bool)
    return torch.cat((active, private), dim=1)


def validate_private_contract(
    score_valid_mask: Any,
    *,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
) -> tuple[torch.Tensor, tuple[str, ...], tuple[Optional[str], ...]]:
    """Validate owner masks and one-column-to-one-physical-target semantics."""

    mask = _as_bool_matrix(score_valid_mask, name="score_valid_mask")
    num_robots, total_columns = map(int, mask.shape)
    active_column_count = int(active_column_count)
    if active_column_count < 0 or total_columns != active_column_count + num_robots:
        raise ValueError(
            "score_valid_mask must have M+N columns; got "
            f"shape={tuple(mask.shape)} M={active_column_count}"
        )

    semantics = tuple(str(value).upper() for value in private_column_semantic)
    if len(semantics) != num_robots or any(
        value not in PRIVATE_SEMANTICS for value in semantics
    ):
        raise ValueError(
            "private_column_semantic must contain one KEEP|NOOP value per robot"
        )
    target_ids = tuple(
        None if value is None else str(value) for value in physical_target_ids
    )
    if len(target_ids) != total_columns:
        raise ValueError(
            "physical_target_ids must contain one value per decision column"
        )

    expected_private = torch.eye(num_robots, dtype=torch.bool)
    if not torch.equal(mask[:, active_column_count:], expected_private):
        raise ValueError(
            "private columns must be owner-only: column M+i is legal only for row i"
        )

    # A collector may retain a tensor-padding column after arbitration has
    # removed that physical target from every public row.  Such an all-masked
    # column is not part of the active action space and therefore cannot
    # conflict with its private KEEP owner.
    live_active_columns = [
        column
        for column in range(active_column_count)
        if bool(mask[:, column].any())
    ]
    active_ids = [target_ids[column] for column in live_active_columns]
    if len(active_ids) != len(set(active_ids)):
        raise ValueError("active decision columns must map one-to-one to physical_target_id")
    if any(value is None for value in target_ids[:active_column_count]):
        raise ValueError("every active decision column requires a physical_target_id")

    keep_ids: list[str] = []
    for robot_idx, semantic in enumerate(semantics):
        target_id = target_ids[active_column_count + robot_idx]
        if semantic == PRIVATE_KEEP:
            if target_id is None:
                raise ValueError("a KEEP private column requires a physical_target_id")
            keep_ids.append(target_id)
        elif target_id is not None:
            raise ValueError("a NOOP private column must not carry a physical_target_id")
    if len(keep_ids) != len(set(keep_ids)):
        raise ValueError("multiple KEEP owners cannot retain the same physical target")
    for robot_idx, semantic in enumerate(semantics):
        if semantic != PRIVATE_KEEP:
            continue
        private_target_id = target_ids[active_column_count + robot_idx]
        duplicate_columns = [
            column
            for column in range(active_column_count)
            if target_ids[column] == private_target_id
        ]
        if any(bool(mask[robot_idx, column]) for column in duplicate_columns):
            raise ValueError(
                "a KEEP owner must use its private column instead of a "
                "duplicate public active cell"
            )
    return mask, semantics, target_ids


def _column_type(column: int, active_column_count: int, semantics: Sequence[str]) -> str:
    if int(column) < int(active_column_count):
        return "ACTIVE"
    return str(semantics[int(column) - int(active_column_count)])


def canonical_action_key(
    action: Sequence[int],
    *,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
) -> tuple[tuple[str, str, int], ...]:
    """Frozen deterministic tie-break: target id, type, then column index."""

    rows: list[tuple[str, str, int]] = []
    for column in action:
        column = int(column)
        semantic = _column_type(
            column, int(active_column_count), private_column_semantic
        )
        physical_id = physical_target_ids[column]
        # NOOP has no physical ID.  A stable explicit token avoids Python's
        # None/string comparison and is part of the action protocol.
        rows.append(("<NOOP>" if physical_id is None else str(physical_id), semantic, column))
    return tuple(rows)


def validate_joint_actions(
    joint_action_columns: Any,
    *,
    score_valid_mask: Any,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
) -> torch.Tensor:
    """Validate action legality, ownership and physical-target uniqueness."""

    mask, semantics, target_ids = validate_private_contract(
        score_valid_mask,
        active_column_count=active_column_count,
        private_column_semantic=private_column_semantic,
        physical_target_ids=physical_target_ids,
    )
    num_robots, total_columns = map(int, mask.shape)
    actions = _as_action_table(joint_action_columns, num_robots=num_robots)
    if bool((actions < 0).any()) or bool((actions >= total_columns).any()):
        raise ValueError("joint action contains an out-of-range decision column")
    robot_index = torch.arange(num_robots).view(1, -1).expand_as(actions)
    if bool((~mask[robot_index, actions]).any()):
        raise ValueError("joint action selects a masked decision cell")
    for action in actions.tolist():
        if len(action) != len(set(int(value) for value in action)):
            raise ValueError("joint action selects the same decision column twice")
        physical = [target_ids[int(column)] for column in action]
        selected_physical = [value for value in physical if value is not None]
        if len(selected_physical) != len(set(selected_physical)):
            raise ValueError("joint action contains a duplicate physical_target_id")
        for robot_idx, column in enumerate(action):
            if int(column) >= int(active_column_count):
                owner = int(column) - int(active_column_count)
                if owner != robot_idx:
                    raise ValueError("private decision column selected by a non-owner")
                if semantics[owner] == PRIVATE_NOOP and target_ids[int(column)] is not None:
                    raise ValueError("NOOP must not execute a physical target")
    return actions


def enumerate_exact_joint_actions(
    score_valid_mask: Any,
    *,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
    allow_noop: bool = True,
    require_at_least_one_action: bool = False,
) -> torch.Tensor:
    """Enumerate all legal exact actions without materialising invalid products.

    ``allow_noop`` controls private NOOP cells only; KEEP remains a physical
    executable action.  ``require_at_least_one_action`` means at least one
    ACTIVE column and is intentionally false for corrected O3b.
    """

    mask, semantics, target_ids = validate_private_contract(
        score_valid_mask,
        active_column_count=active_column_count,
        private_column_semantic=private_column_semantic,
        physical_target_ids=physical_target_ids,
    )
    num_robots = int(mask.shape[0])
    choices: list[list[int]] = []
    for robot_idx in range(num_robots):
        row = torch.nonzero(mask[robot_idx], as_tuple=False).flatten().tolist()
        if not bool(allow_noop):
            row = [
                column
                for column in row
                if not (
                    column == int(active_column_count) + robot_idx
                    and semantics[robot_idx] == PRIVATE_NOOP
                )
            ]
        if not row:
            return torch.empty((0, num_robots), dtype=torch.long)
        choices.append([int(column) for column in row])

    result: list[list[int]] = []

    def visit(
        robot_idx: int,
        current: list[int],
        used_columns: set[int],
        used_physical: set[str],
    ) -> None:
        if robot_idx == num_robots:
            if bool(require_at_least_one_action) and not any(
                int(column) < int(active_column_count) for column in current
            ):
                return
            result.append(list(current))
            return
        for column in choices[robot_idx]:
            if column in used_columns:
                continue
            physical_id = target_ids[column]
            if physical_id is not None and physical_id in used_physical:
                continue
            current.append(column)
            used_columns.add(column)
            if physical_id is not None:
                used_physical.add(physical_id)
            visit(robot_idx + 1, current, used_columns, used_physical)
            if physical_id is not None:
                used_physical.remove(physical_id)
            used_columns.remove(column)
            current.pop()

    visit(0, [], set(), set())
    actions = torch.tensor(result, dtype=torch.long)
    if actions.numel() == 0:
        actions = torch.empty((0, num_robots), dtype=torch.long)
    validate_joint_actions(
        actions,
        score_valid_mask=mask,
        active_column_count=active_column_count,
        private_column_semantic=semantics,
        physical_target_ids=target_ids,
    )
    return actions


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def joint_action_protocol_hash(
    joint_action_columns: Any,
    *,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
    allow_noop: bool,
    require_at_least_one_action: bool,
) -> str:
    actions = torch.as_tensor(joint_action_columns, dtype=torch.long).tolist()
    return _stable_hash(
        {
            "active_column_count": int(active_column_count),
            "joint_action_columns": actions,
            "private_column_semantic": [str(value) for value in private_column_semantic],
            "physical_target_ids": list(physical_target_ids),
            "joint_allow_noop": bool(allow_noop),
            "joint_require_at_least_one_action": bool(
                require_at_least_one_action
            ),
        }
    )


@dataclass(frozen=True)
class JointProjectionResult:
    """All exact labels and diagnostics derived from one complete table."""

    fields: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return dict(self.fields)


def _optimal_indices(values: torch.Tensor, tolerance: float) -> list[int]:
    if values.numel() == 0:
        return []
    maximum = float(values.max().item())
    return [
        index
        for index, value in enumerate(values.tolist())
        if maximum - float(value) <= float(tolerance)
    ]


def _canonical_index(
    indices: Sequence[int],
    actions: torch.Tensor,
    *,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
) -> int:
    if not indices:
        raise ValueError("cannot select a canonical action from an empty set")
    return min(
        (int(index) for index in indices),
        key=lambda index: canonical_action_key(
            actions[index].tolist(),
            active_column_count=active_column_count,
            private_column_semantic=private_column_semantic,
            physical_target_ids=physical_target_ids,
        ),
    )


def _matrix_action_values(
    matrix: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if actions.numel() == 0:
        return torch.empty((0,), dtype=torch.float64), torch.empty((0,), dtype=torch.bool)
    robot_index = torch.arange(actions.shape[1]).view(1, -1).expand_as(actions)
    selected = matrix[robot_index, actions]
    valid = torch.isfinite(selected).all(dim=1)
    totals = torch.full((actions.shape[0],), float("-inf"), dtype=torch.float64)
    totals[valid] = selected[valid].sum(dim=1)
    return totals, valid


def project_joint_table(
    joint_action_columns: Any,
    joint_returns: Any,
    *,
    score_valid_mask: Any,
    active_column_count: int,
    private_column_semantic: Sequence[str],
    physical_target_ids: Sequence[Optional[str]],
    return_tie_tolerance: float = 0.0,
    evaluation_returns: Any = None,
    joint_return_components: Any = None,
    allow_noop: bool = True,
    require_at_least_one_action: bool = False,
) -> JointProjectionResult:
    """Recompute the complete exact O3b label/audit contract."""

    mask, semantics, target_ids = validate_private_contract(
        score_valid_mask,
        active_column_count=active_column_count,
        private_column_semantic=private_column_semantic,
        physical_target_ids=physical_target_ids,
    )
    actions = validate_joint_actions(
        joint_action_columns,
        score_valid_mask=mask,
        active_column_count=active_column_count,
        private_column_semantic=semantics,
        physical_target_ids=target_ids,
    )
    if actions.shape[0] == 0:
        raise ValueError("an exact joint table cannot be empty")
    returns = torch.as_tensor(joint_returns, dtype=torch.float64).detach().cpu()
    if returns.dim() != 1 or int(returns.numel()) != int(actions.shape[0]):
        raise ValueError("joint_returns must have shape [A]")
    if not bool(torch.isfinite(returns).all()):
        raise ValueError("joint_returns must be finite")
    tie_tolerance = float(return_tie_tolerance)
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0.0:
        raise ValueError("return_tie_tolerance must be finite and non-negative")

    num_robots, total_columns = map(int, mask.shape)
    mplus = torch.full((num_robots, total_columns), float("nan"), dtype=torch.float64)
    mminus = torch.full_like(mplus, float("nan"))
    positive_count = torch.zeros_like(mask, dtype=torch.long)
    negative_count = torch.zeros_like(mask, dtype=torch.long)
    for robot_idx in range(num_robots):
        row_actions = actions[:, robot_idx]
        for column in range(total_columns):
            if not bool(mask[robot_idx, column]):
                continue
            positive = row_actions == column
            negative = ~positive
            positive_count[robot_idx, column] = int(positive.sum().item())
            negative_count[robot_idx, column] = int(negative.sum().item())
            if bool(positive.any()):
                mplus[robot_idx, column] = returns[positive].max()
            if bool(negative.any()):
                mminus[robot_idx, column] = returns[negative].max()
    mplus_feasible = mask & (positive_count > 0)
    mminus_feasible = mask & (negative_count > 0)
    advantage_mask = mplus_feasible & mminus_feasible
    advantage = torch.full_like(mplus, float("nan"))
    advantage[advantage_mask] = (
        mplus[advantage_mask] - mminus[advantage_mask]
    )

    numerical_tolerance = max(
        1.0e-12,
        1.0e-12 * max(1.0, float(returns.abs().max().item())),
    )
    exact_best = _optimal_indices(returns, numerical_tolerance)
    practical_best = _optimal_indices(returns, tie_tolerance)
    canonical_index = _canonical_index(
        exact_best,
        actions,
        active_column_count=active_column_count,
        private_column_semantic=semantics,
        physical_target_ids=target_ids,
    )

    matrix_sets: dict[str, list[int]] = {}
    matrix_canonical: dict[str, Optional[int]] = {}
    for name, matrix in (("mplus", mplus), ("advantage", advantage)):
        totals, valid_actions = _matrix_action_values(matrix, actions)
        if not bool(valid_actions.any()):
            matrix_sets[name] = []
            matrix_canonical[name] = None
            continue
        valid_indices = torch.nonzero(valid_actions, as_tuple=False).flatten()
        valid_totals = totals[valid_indices]
        local_best = _optimal_indices(valid_totals, numerical_tolerance)
        global_best = [int(valid_indices[index].item()) for index in local_best]
        matrix_sets[name] = global_best
        matrix_canonical[name] = _canonical_index(
            global_best,
            actions,
            active_column_count=active_column_count,
            private_column_semantic=semantics,
            physical_target_ids=target_ids,
        )

    eval_returns = returns if evaluation_returns is None else torch.as_tensor(
        evaluation_returns, dtype=torch.float64
    ).detach().cpu()
    if eval_returns.shape != returns.shape or not bool(torch.isfinite(eval_returns).all()):
        raise ValueError("evaluation_returns must be finite with shape [A]")
    eval_best = float(eval_returns.max().item())
    eval_range = eval_best - float(eval_returns.min().item()) + 1.0e-12
    projection: dict[str, Any] = {}
    for name in ("mplus", "advantage"):
        selected = matrix_canonical[name]
        optimal_set = matrix_sets[name]
        if selected is None:
            projection[name] = {
                "canonical_recovery": False,
                "optimal_set_existence_hit": False,
                "optimal_set_safe": False,
                "normalized_projection_regret": None,
                "normalized_worst_tie_regret": None,
            }
            continue
        projection[name] = {
            "canonical_recovery": int(selected) == int(canonical_index),
            "optimal_set_existence_hit": bool(
                set(optimal_set).intersection(practical_best)
            ),
            "optimal_set_safe": bool(optimal_set)
            and set(optimal_set).issubset(set(practical_best)),
            "normalized_projection_regret": float(
                (eval_best - float(eval_returns[selected].item())) / eval_range
            ),
            "normalized_worst_tie_regret": float(
                (
                    eval_best
                    - min(float(eval_returns[index].item()) for index in optimal_set)
                )
                / eval_range
            ),
        }

    private_columns = torch.arange(
        int(active_column_count), int(active_column_count) + num_robots
    )
    all_private_matches = (actions == private_columns.view(1, -1)).all(dim=1)
    all_private_indices = torch.nonzero(
        all_private_matches, as_tuple=False
    ).flatten().tolist()
    action_lookup = {
        tuple(int(column) for column in action): index
        for index, action in enumerate(actions.tolist())
    }
    single_pair = torch.full_like(mplus, float("nan"))
    single_pair_mask = torch.zeros_like(mask)
    private_action = [int(active_column_count) + row for row in range(num_robots)]
    for robot_idx in range(num_robots):
        for column in range(total_columns):
            if not bool(mask[robot_idx, column]):
                continue
            forced = list(private_action)
            forced[robot_idx] = int(column)
            action_index = action_lookup.get(tuple(forced))
            if action_index is None:
                continue
            single_pair[robot_idx, column] = returns[action_index]
            single_pair_mask[robot_idx, column] = True
    single_totals, single_valid_actions = _matrix_action_values(single_pair, actions)
    single_best: list[int] = []
    single_canonical: Optional[int] = None
    if bool(single_valid_actions.any()):
        valid_indices = torch.nonzero(single_valid_actions, as_tuple=False).flatten()
        local_best = _optimal_indices(
            single_totals[valid_indices], numerical_tolerance
        )
        single_best = [int(valid_indices[index].item()) for index in local_best]
        single_canonical = _canonical_index(
            single_best,
            actions,
            active_column_count=active_column_count,
            private_column_semantic=semantics,
            physical_target_ids=target_ids,
        )
    matrix_sets["single_pair_o1"] = single_best
    matrix_canonical["single_pair_o1"] = single_canonical
    if single_canonical is None:
        projection["single_pair_o1"] = {
            "canonical_recovery": False,
            "optimal_set_existence_hit": False,
            "optimal_set_safe": False,
            "normalized_projection_regret": None,
            "normalized_worst_tie_regret": None,
        }
    else:
        projection["single_pair_o1"] = {
            "canonical_recovery": int(single_canonical) == int(canonical_index),
            "optimal_set_existence_hit": bool(
                set(single_best).intersection(practical_best)
            ),
            "optimal_set_safe": bool(single_best)
            and set(single_best).issubset(set(practical_best)),
            "normalized_projection_regret": float(
                (eval_best - float(eval_returns[single_canonical].item()))
                / eval_range
            ),
            "normalized_worst_tie_regret": float(
                (
                    eval_best
                    - min(float(eval_returns[index].item()) for index in single_best)
                )
                / eval_range
            ),
        }
    full_active = (actions < int(active_column_count)).all(dim=1)
    full_active_indices = torch.nonzero(full_active, as_tuple=False).flatten()
    full_active_best_index: Optional[int] = None
    if full_active_indices.numel() > 0:
        local_returns = returns[full_active_indices]
        local_best = _optimal_indices(local_returns, numerical_tolerance)
        global_best = [int(full_active_indices[index].item()) for index in local_best]
        full_active_best_index = _canonical_index(
            global_best,
            actions,
            active_column_count=active_column_count,
            private_column_semantic=semantics,
            physical_target_ids=target_ids,
        )

    components = None
    if joint_return_components is not None:
        components = torch.as_tensor(
            joint_return_components, dtype=torch.float64
        ).detach().cpu()
        if components.dim() != 2 or int(components.shape[0]) != int(actions.shape[0]):
            raise ValueError("joint_return_components must have shape [A,C_R]")
        if not bool(torch.isfinite(components).all()):
            raise ValueError("joint_return_components must be finite")

    action_hash = joint_action_protocol_hash(
        actions,
        active_column_count=active_column_count,
        private_column_semantic=semantics,
        physical_target_ids=target_ids,
        allow_noop=allow_noop,
        require_at_least_one_action=require_at_least_one_action,
    )
    fields: dict[str, Any] = {
        "joint_action_columns": actions,
        "joint_returns": returns,
        "joint_table_complete": True,
        "joint_action_count_total": int(actions.shape[0]),
        "joint_action_count_evaluated": int(actions.shape[0]),
        "joint_allow_noop": bool(allow_noop),
        "joint_require_at_least_one_action": bool(require_at_least_one_action),
        "all_private_action_present": len(all_private_indices) == 1,
        "all_private_action_index": (
            int(all_private_indices[0]) if len(all_private_indices) == 1 else None
        ),
        "all_private_action_hash": (
            _stable_hash(actions[all_private_indices[0]].tolist())
            if len(all_private_indices) == 1
            else None
        ),
        "joint_action_hash": action_hash,
        "physical_target_id": list(target_ids),
        "private_column_semantic": list(semantics),
        "score_valid_mask": mask,
        "teacher_matrix_mplus": mplus,
        "teacher_matrix_mminus": mminus,
        "teacher_matrix_advantage": advantage,
        "teacher_matrix_single_pair_o1": single_pair,
        "mplus_feasible_mask": mplus_feasible,
        "mminus_feasible_mask": mminus_feasible,
        "mplus_support_ok_mask": mplus_feasible.clone(),
        "mminus_support_ok_mask": mminus_feasible.clone(),
        "mplus_measured_mask": mplus_feasible.clone(),
        "mminus_measured_mask": mminus_feasible.clone(),
        "advantage_measured_mask": advantage_mask.clone(),
        "mplus_mask": mplus_feasible.clone(),
        "mminus_mask": mminus_feasible.clone(),
        "advantage_mask": advantage_mask.clone(),
        "single_pair_o1_mask": single_pair_mask,
        "edge_positive_action_count_total": positive_count,
        "edge_negative_action_count_total": negative_count,
        "edge_positive_sample_count": positive_count.clone(),
        "edge_negative_sample_count": negative_count.clone(),
        "required_positive_support": positive_count.clone(),
        "required_negative_support": negative_count.clone(),
        "snapshot_support_complete": bool(
            torch.equal(mplus_feasible, mask)
            and torch.equal(mminus_feasible, mask & (negative_count > 0))
        ),
        "return_tie_tolerance": tie_tolerance,
        "return_optimal_action_set": exact_best,
        "return_practical_action_set": practical_best,
        "canonical_best_action_index": int(canonical_index),
        "canonical_best_assignment": actions[canonical_index].clone(),
        "direct_best_return": float(returns[canonical_index].item()),
        "teacher_best_kind": "direct",
        "matrix_optimal_action_sets": matrix_sets,
        "matrix_canonical_action_indices": matrix_canonical,
        "projection_audit": projection,
        "full_active_action_count": int(full_active.sum().item()),
        "full_active_feasible": bool(full_active.any()),
        "full_active_best_action_index": full_active_best_index,
        "teacher_label_exact_or_sampled": "exact",
        "joint_sampling_budget": int(actions.shape[0]),
        "joint_sampling_coverage_ratio": 1.0,
    }
    if components is not None:
        fields["joint_return_components"] = components
    return JointProjectionResult(fields=fields)


__all__ = [
    "JointProjectionResult",
    "PRIVATE_KEEP",
    "PRIVATE_KEEP_HANDOFF_PROTOCOL",
    "PRIVATE_NOOP",
    "build_score_valid_mask",
    "canonical_action_key",
    "enumerate_exact_joint_actions",
    "joint_action_protocol_hash",
    "project_joint_table",
    "validate_joint_actions",
    "validate_private_contract",
]
