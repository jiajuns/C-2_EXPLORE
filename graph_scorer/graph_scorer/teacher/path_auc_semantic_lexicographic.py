"""Noise-equivalent Path-AUC action selection with frozen semantic tie-breaks.

Path-AUC remains the only criterion outside the central best action's
action-specific replay-noise equivalence set.  Semantic reordering is further
restricted to the contiguous Path-AUC prefix containing no outside action;
non-prefix equivalent actions remain in the untouched Path-AUC suffix.  The
module emits two independent, pre-registered lexicographic policies:

``transition_novelty``
    transition novelty, then the lower action-table index.

``room_novelty``
    room novelty, then the lower action-table index.

The policies are never blended and the bundle deliberately has no combined
winner.  Every central and replay policy is represented as a strict ordinal
joint-action table and reprojected through the complete exact action table.
Semantic values are not consulted when ordering actions outside the frozen
equivalence set.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from typing import Any, Dict, Mapping, Sequence

import torch

from graph_scorer.teacher.joint_projection import (
    enumerate_exact_joint_actions,
    project_joint_table,
)
from graph_scorer.teacher.rank_noise import exact_rank_epsilon_num


SCHEMA = "path_auc_semantic_lexicographic.v1"
POLICY_TRANSITION_NOVELTY = "transition_novelty"
POLICY_ROOM_NOVELTY = "room_novelty"
POLICY_ORDERS = {
    POLICY_TRANSITION_NOVELTY: (
        "transition_novelty",
        "canonical_action_index",
    ),
    POLICY_ROOM_NOVELTY: (
        "room_novelty",
        "canonical_action_index",
    ),
}
REPLAY_QUANTILE = 0.95
REPLAY_QUANTILE_METHOD = "torch_linear_q95"
MATERIALIZED_BUNDLE_KEY = "path_auc_semantic_lexicographic_tiebreak"
PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA = (
    "privileged_semantic_joint_outcomes.v1"
)
PRIVILEGED_SEMANTIC_COMPONENT_NAMES = (
    "transition_novelty_cells",
    "room_novelty_cells",
)

_PROTECTED_FIELDS = (
    "joint_action_columns",
    "joint_returns",
    "joint_returns_by_seed",
    "teacher_matrix_mplus",
    "teacher_matrix_mminus",
    "teacher_matrix_advantage",
    "canonical_best_action_index",
    "canonical_best_assignment",
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tensor_bit_sha256(value: Any) -> str:
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(
        character in "0123456789abcdef" for character in text
    )


def _require_fields(
    sample: Mapping[str, Any], fields: Sequence[str], *, source: str
) -> None:
    missing = sorted(field for field in fields if field not in sample)
    if missing:
        raise KeyError(f"{source}: missing required fields {missing}")


def _protected_hashes(
    sample: Mapping[str, Any], *, source: str
) -> Dict[str, str]:
    _require_fields(sample, _PROTECTED_FIELDS, source=source)
    return {
        field: _tensor_bit_sha256(sample[field])
        for field in _PROTECTED_FIELDS
    }


def _assert_tensor_equal(
    left: Any, right: Any, *, key: str, source: str
) -> None:
    left_tensor = torch.as_tensor(left).detach().cpu()
    right_tensor = torch.as_tensor(right).detach().cpu()
    if left_tensor.dtype != right_tensor.dtype or tuple(
        left_tensor.shape
    ) != tuple(right_tensor.shape):
        raise ValueError(f"{source}: {key} dtype/shape drifted")
    if left_tensor.dtype.is_floating_point:
        equal = torch.allclose(
            left_tensor,
            right_tensor,
            atol=0.0,
            rtol=0.0,
            equal_nan=True,
        )
    else:
        equal = torch.equal(left_tensor, right_tensor)
    if not bool(equal):
        raise ValueError(f"{source}: {key} failed exact recomputation")


def _assert_recursive_bit_equal(
    actual: Any,
    expected: Any,
    *,
    path: str,
    source: str,
) -> None:
    """Recursively require exact serialized type/layout/bit equality."""

    if isinstance(actual, torch.Tensor) or isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not isinstance(
            expected, torch.Tensor
        ):
            raise TypeError(f"{source}: {path} tensor type drifted")
        if actual.dtype != expected.dtype or tuple(actual.shape) != tuple(
            expected.shape
        ):
            raise ValueError(f"{source}: {path} tensor dtype/shape drifted")
        if _tensor_bit_sha256(actual) != _tensor_bit_sha256(expected):
            raise ValueError(f"{source}: {path} tensor bits drifted")
        return
    if isinstance(actual, Mapping) or isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or not isinstance(expected, Mapping):
            raise TypeError(f"{source}: {path} mapping type drifted")
        if set(actual) != set(expected):
            missing = sorted(set(expected) - set(actual))
            extra = sorted(set(actual) - set(expected))
            raise KeyError(
                f"{source}: {path} mapping keys drifted; "
                f"missing={missing} extra={extra}"
            )
        for key in sorted(expected, key=str):
            _assert_recursive_bit_equal(
                actual[key],
                expected[key],
                path=f"{path}.{key}",
                source=source,
            )
        return
    if isinstance(actual, (list, tuple)) or isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected):
            raise TypeError(f"{source}: {path} sequence type drifted")
        if len(actual) != len(expected):
            raise ValueError(f"{source}: {path} sequence length drifted")
        for index, (actual_item, expected_item) in enumerate(
            zip(actual, expected)
        ):
            _assert_recursive_bit_equal(
                actual_item,
                expected_item,
                path=f"{path}[{index}]",
                source=source,
            )
        return
    if isinstance(expected, float) or isinstance(actual, float):
        if type(actual) is not float or type(expected) is not float:
            raise TypeError(f"{source}: {path} float type drifted")
        if struct.pack(">d", actual) != struct.pack(">d", expected):
            raise ValueError(f"{source}: {path} float bits drifted")
        return
    if type(actual) is not type(expected):
        raise TypeError(f"{source}: {path} scalar type drifted")
    if actual != expected:
        raise ValueError(f"{source}: {path} scalar value drifted")


def _validate_complete_path_auc_table(
    sample: Mapping[str, Any], *, source: str
) -> Dict[str, Any]:
    required = (
        "teacher_label_exact_or_sampled",
        "joint_table_complete",
        "joint_action_count_total",
        "joint_action_count_evaluated",
        "joint_action_columns",
        "joint_action_hash",
        "joint_returns",
        "joint_returns_by_seed",
        "joint_return_objective",
        "joint_return_formula_id",
        "joint_return_formula_weights",
        "rank_replay_repeat_count",
        "selection_seed_panel_sha256",
        "pair_label_mask",
        "score_valid_mask",
        "private_column_semantic",
        "physical_target_id",
        "joint_allow_noop",
        "joint_require_at_least_one_action",
        "return_tie_tolerance",
        "teacher_matrix_mplus",
        "teacher_matrix_mminus",
        "teacher_matrix_advantage",
        "canonical_best_action_index",
        "canonical_best_assignment",
    )
    _require_fields(sample, required, source=source)
    if sample["teacher_label_exact_or_sampled"] != "exact":
        raise ValueError(f"{source}: exact joint sample is required")
    if sample["joint_table_complete"] is not True:
        raise ValueError(f"{source}: complete joint action table is required")
    if sample["joint_return_objective"] != "rollout_path_auc" or sample[
        "joint_return_formula_id"
    ] != "deadline_team_union_coverage_auc_path_v1":
        raise ValueError(f"{source}: exact rollout_path_auc objective is required")
    weights = sample["joint_return_formula_weights"]
    if not isinstance(weights, Mapping) or dict(weights) != {
        "coverage_auc_path_pp": 1.0
    }:
        raise ValueError(f"{source}: Path-AUC return formula weights drifted")
    if not _is_sha256(sample["selection_seed_panel_sha256"]):
        raise ValueError(f"{source}: selection seed panel hash must be SHA-256")

    pair_mask = torch.as_tensor(
        sample["pair_label_mask"], dtype=torch.bool
    ).detach().cpu()
    score_mask = torch.as_tensor(
        sample["score_valid_mask"], dtype=torch.bool
    ).detach().cpu()
    actions = torch.as_tensor(
        sample["joint_action_columns"], dtype=torch.long
    ).detach().cpu()
    if pair_mask.dim() != 2:
        raise ValueError(f"{source}: pair_label_mask must have shape [N,M]")
    num_robots, active_columns = map(int, pair_mask.shape)
    if tuple(score_mask.shape) != (
        num_robots,
        active_columns + num_robots,
    ):
        raise ValueError(f"{source}: score_valid_mask must have shape [N,M+N]")
    if actions.dim() != 2 or int(actions.shape[1]) != num_robots:
        raise ValueError(f"{source}: joint_action_columns must have shape [A,N]")
    action_count = int(actions.shape[0])
    if action_count <= 0 or int(sample["joint_action_count_total"]) != action_count or int(
        sample["joint_action_count_evaluated"]
    ) != action_count:
        raise ValueError(f"{source}: exact joint action counts are incomplete")
    expected_actions = enumerate_exact_joint_actions(
        score_mask,
        active_column_count=active_columns,
        private_column_semantic=sample["private_column_semantic"],
        physical_target_ids=sample["physical_target_id"],
        allow_noop=bool(sample["joint_allow_noop"]),
        require_at_least_one_action=bool(
            sample["joint_require_at_least_one_action"]
        ),
    )
    if not torch.equal(actions, expected_actions):
        raise ValueError(
            f"{source}: joint action rows are not the complete exact enumeration"
        )

    replay_count = int(sample["rank_replay_repeat_count"])
    if replay_count < 3:
        raise ValueError(f"{source}: at least three paired selection replays are required")
    returns_by_replay = torch.as_tensor(
        sample["joint_returns_by_seed"], dtype=torch.float64
    ).detach().cpu()
    central_returns = torch.as_tensor(
        sample["joint_returns"], dtype=torch.float64
    ).detach().cpu()
    if tuple(returns_by_replay.shape) != (action_count, replay_count):
        raise ValueError(f"{source}: joint_returns_by_seed must have shape [A,R]")
    if tuple(central_returns.shape) != (action_count,):
        raise ValueError(f"{source}: joint_returns must have shape [A]")
    if not bool(torch.isfinite(returns_by_replay).all()) or not bool(
        torch.isfinite(central_returns).all()
    ):
        raise ValueError(f"{source}: Path-AUC action returns must be finite")
    if bool(
        ((returns_by_replay < 0.0) | (returns_by_replay > 100.0 + 1.0e-6)).any()
    ):
        raise ValueError(f"{source}: Path-AUC action returns must be percentage points")
    if not torch.equal(returns_by_replay.mean(dim=1), central_returns):
        raise ValueError(f"{source}: central Path-AUC return is not the replay mean")

    projection_kwargs = {
        "score_valid_mask": score_mask,
        "active_column_count": active_columns,
        "private_column_semantic": sample["private_column_semantic"],
        "physical_target_ids": sample["physical_target_id"],
        "return_tie_tolerance": float(sample["return_tie_tolerance"]),
        "allow_noop": bool(sample["joint_allow_noop"]),
        "require_at_least_one_action": bool(
            sample["joint_require_at_least_one_action"]
        ),
    }
    recomputed = project_joint_table(
        actions, central_returns, **projection_kwargs
    ).as_dict()
    if str(sample["joint_action_hash"]) != str(recomputed["joint_action_hash"]):
        raise ValueError(f"{source}: joint action hash is not reproducible")
    for field in (
        "teacher_matrix_mplus",
        "teacher_matrix_mminus",
        "teacher_matrix_advantage",
        "canonical_best_assignment",
    ):
        _assert_tensor_equal(
            sample[field],
            recomputed[field],
            key=f"canonical.{field}",
            source=source,
        )
    if int(sample["canonical_best_action_index"]) != int(
        recomputed["canonical_best_action_index"]
    ):
        raise ValueError(f"{source}: canonical best action index drifted")
    return {
        "actions": actions,
        "returns_by_replay": returns_by_replay,
        "central_returns": central_returns,
        "action_count": action_count,
        "replay_count": replay_count,
        "projection_kwargs": projection_kwargs,
    }


def _novelty_table(
    value: Any,
    *,
    name: str,
    action_count: int,
    replay_count: int,
    source: str,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
    if tuple(tensor.shape) != (action_count, replay_count):
        raise ValueError(f"{source}: {name} must have shape [A,R]")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{source}: {name} must be finite on the complete table")
    return tensor


def _noise_equivalence(
    returns_by_replay: torch.Tensor,
    *,
    train_return_iqr: float,
) -> Dict[str, Any]:
    central = returns_by_replay.mean(dim=1)
    best_value = central.max()
    best_indices = torch.nonzero(
        central == best_value, as_tuple=False
    ).flatten()
    reference_index = int(best_indices.min().item())
    central_gap = central[reference_index] - central
    replay_gap = returns_by_replay[reference_index].view(1, -1) - returns_by_replay
    replay_gap_deviation = (replay_gap - central_gap.view(-1, 1)).abs()
    q95 = torch.quantile(
        replay_gap_deviation,
        REPLAY_QUANTILE,
        dim=1,
        interpolation="linear",
    )
    epsilon = exact_rank_epsilon_num(float(train_return_iqr))
    halfwidth = q95 + float(epsilon)
    equivalent = central_gap <= halfwidth
    if not bool(equivalent[reference_index]):
        raise RuntimeError("Path-AUC reference action left its own equivalence set")
    return {
        "reference_action_index": reference_index,
        "central_path_auc": central,
        "central_gap_from_best": central_gap,
        "replay_gap_from_central_best": replay_gap,
        "replay_gap_deviation": replay_gap_deviation,
        "replay_gap_deviation_q95": q95,
        "action_noise_halfwidth": halfwidth,
        "equivalence_mask": equivalent,
        "epsilon_num": float(epsilon),
    }


def _path_auc_order(path_auc: torch.Tensor) -> list[int]:
    order = list(range(int(path_auc.numel())))
    order.sort(
        key=lambda index: (-float(path_auc[index].item()), int(index))
    )
    return order


def _ordered_indices(
    *,
    path_auc: torch.Tensor,
    transition: torch.Tensor,
    room: torch.Tensor,
    equivalent: torch.Tensor,
    policy: str,
) -> Dict[str, Any]:
    if policy not in POLICY_ORDERS:
        raise ValueError(f"unsupported lexical policy {policy!r}")
    baseline = _path_auc_order(path_auc)
    # Semantic reordering is safe only in the contiguous Path-AUC prefix that
    # contains no outside action.  An equivalent action appearing after the
    # first outside action remains recorded as noise-equivalent, but it is
    # deferred to the untouched Path-AUC suffix so no pair containing outside
    # can flip.
    safe_inside: list[int] = []
    for index in baseline:
        if not bool(equivalent[index]):
            break
        safe_inside.append(int(index))
    safe_mask = torch.zeros_like(equivalent)
    if safe_inside:
        safe_mask[torch.tensor(safe_inside, dtype=torch.long)] = True
    deferred_inside = [
        int(index)
        for index in baseline
        if bool(equivalent[index]) and not bool(safe_mask[index])
    ]
    semantic_candidates = list(safe_inside)
    if policy == POLICY_TRANSITION_NOVELTY:
        semantic_candidates.sort(
            key=lambda index: (
                -float(transition[index].item()),
                int(index),
            )
        )
    else:
        semantic_candidates.sort(
            key=lambda index: (
                -float(room[index].item()),
                int(index),
            )
        )
    winner = int(semantic_candidates[0]) if semantic_candidates else None
    # Express only the selected semantic winner.  Every other action retains
    # its exact Path-AUC desc/index order, including the remaining safe-prefix
    # actions.  This is stricter and easier to audit than a full semantic sort.
    order = list(baseline)
    if winner is not None:
        order.remove(winner)
        order.insert(0, winner)
    return {
        "order": [int(index) for index in order],
        "path_auc_order": baseline,
        "order_safe_equivalence_mask": safe_mask,
        "order_safe_equivalence_action_indices": safe_inside,
        "deferred_equivalent_action_indices": deferred_inside,
        "semantic_winner_action_index": winner,
        "semantic_tiebreak_considered": len(safe_inside) > 1,
        "semantic_tiebreak_changed_order": (
            winner is not None and winner != int(baseline[0])
        ),
    }


def _ordinal_scores(order: Sequence[int], action_count: int) -> torch.Tensor:
    if sorted(int(index) for index in order) != list(range(action_count)):
        raise RuntimeError("lexicographic order is not a complete action permutation")
    scores = torch.empty((action_count,), dtype=torch.float64)
    for position, action_index in enumerate(order):
        scores[int(action_index)] = float(action_count - position)
    return scores


def _assert_outside_order_preserved(
    order: Sequence[int],
    *,
    path_auc: torch.Tensor,
    equivalent: torch.Tensor,
) -> int:
    baseline = _path_auc_order(path_auc)
    baseline_position = {
        int(action_index): position
        for position, action_index in enumerate(baseline)
    }
    final_position = {
        int(action_index): position
        for position, action_index in enumerate(order)
    }
    checked = 0
    action_count = len(baseline)
    for left in range(action_count):
        for right in range(left + 1, action_count):
            if bool(equivalent[left]) and bool(equivalent[right]):
                continue
            baseline_left_first = baseline_position[left] < baseline_position[right]
            final_left_first = final_position[left] < final_position[right]
            checked += 1
            if baseline_left_first != final_left_first:
                raise RuntimeError(
                    "semantic tie-break changed a Path-AUC pair containing "
                    "an outside action"
                )
    return checked


def _build_policy(
    sample: Mapping[str, Any],
    contract: Mapping[str, Any],
    noise: Mapping[str, Any],
    *,
    transition_by_replay: torch.Tensor,
    room_by_replay: torch.Tensor,
    policy: str,
) -> Dict[str, Any]:
    action_count = int(contract["action_count"])
    replay_count = int(contract["replay_count"])
    equivalent = torch.as_tensor(noise["equivalence_mask"], dtype=torch.bool)
    transition_central = transition_by_replay.mean(dim=1)
    room_central = room_by_replay.mean(dim=1)
    central_order_result = _ordered_indices(
        path_auc=contract["central_returns"],
        transition=transition_central,
        room=room_central,
        equivalent=equivalent,
        policy=policy,
    )
    central_order = central_order_result["order"]
    if not bool(equivalent[int(central_order[0])]):
        raise RuntimeError("central semantic winner is outside Path-AUC equivalence")
    central_outside_pairs = _assert_outside_order_preserved(
        central_order,
        path_auc=contract["central_returns"],
        equivalent=equivalent,
    )
    central_scores = _ordinal_scores(central_order, action_count)
    strict_projection_kwargs = dict(contract["projection_kwargs"])
    strict_projection_kwargs["return_tie_tolerance"] = 0.0
    central_projection = project_joint_table(
        contract["actions"], central_scores, **strict_projection_kwargs
    ).as_dict()

    replay_orders: list[list[int]] = []
    replay_path_auc_orders: list[list[int]] = []
    replay_safe_masks = torch.zeros(
        (replay_count, action_count), dtype=torch.bool
    )
    replay_safe_indices: list[list[int]] = []
    replay_deferred_indices: list[list[int]] = []
    replay_semantic_considered = torch.zeros((replay_count,), dtype=torch.bool)
    replay_semantic_changed = torch.zeros((replay_count,), dtype=torch.bool)
    replay_semantic_winner = torch.full(
        (replay_count,), fill_value=-1, dtype=torch.long
    )
    replay_scores = torch.empty(
        (action_count, replay_count), dtype=torch.float64
    )
    replay_selected = torch.empty((replay_count,), dtype=torch.long)
    replay_projections: list[Mapping[str, Any]] = []
    replay_outside_pairs = 0
    for replay_index in range(replay_count):
        order_result = _ordered_indices(
            path_auc=contract["returns_by_replay"][:, replay_index],
            transition=transition_by_replay[:, replay_index],
            room=room_by_replay[:, replay_index],
            equivalent=equivalent,
            policy=policy,
        )
        order = order_result["order"]
        replay_outside_pairs += _assert_outside_order_preserved(
            order,
            path_auc=contract["returns_by_replay"][:, replay_index],
            equivalent=equivalent,
        )
        scores = _ordinal_scores(order, action_count)
        replay_orders.append(order)
        replay_path_auc_orders.append(order_result["path_auc_order"])
        replay_safe_masks[replay_index] = order_result[
            "order_safe_equivalence_mask"
        ]
        replay_safe_indices.append(
            order_result["order_safe_equivalence_action_indices"]
        )
        replay_deferred_indices.append(
            order_result["deferred_equivalent_action_indices"]
        )
        replay_semantic_considered[replay_index] = bool(
            order_result["semantic_tiebreak_considered"]
        )
        replay_semantic_changed[replay_index] = bool(
            order_result["semantic_tiebreak_changed_order"]
        )
        semantic_winner = order_result["semantic_winner_action_index"]
        if semantic_winner is not None:
            replay_semantic_winner[replay_index] = int(semantic_winner)
        replay_scores[:, replay_index] = scores
        replay_selected[replay_index] = int(order[0])
        replay_projections.append(
            project_joint_table(
                contract["actions"], scores, **strict_projection_kwargs
            ).as_dict()
        )

    replay_mplus = torch.stack(
        [projection["teacher_matrix_mplus"] for projection in replay_projections],
        dim=0,
    )
    replay_mminus = torch.stack(
        [projection["teacher_matrix_mminus"] for projection in replay_projections],
        dim=0,
    )
    replay_advantage = torch.stack(
        [
            projection["teacher_matrix_advantage"]
            for projection in replay_projections
        ],
        dim=0,
    )
    provenance = {
        "schema": SCHEMA,
        "policy": policy,
        "lexicographic_order": list(POLICY_ORDERS[policy]),
        "higher_novelty_is_better": True,
        "final_tie_break": "lower_joint_action_table_index",
        "equivalence_set_source": "central_path_auc_action_noise",
        "equivalence_set_frozen_for_all_replays": True,
        "semantic_scope": "path_auc_contiguous_safe_prefix_of_equivalence_set_only",
        "nonprefix_equivalent_action_policy": "defer_to_unchanged_path_auc_suffix",
        "outside_order": "path_auc_desc_then_lower_action_index",
        "outside_pair_scope": "every_pair_with_at_least_one_outside_action",
        "outside_path_auc_order_preserved": True,
        "ordinal_score_semantics": "strict_order_only_not_cardinal_utility",
        "policy_blending_allowed": False,
        "posthoc_policy_selection_allowed": False,
        "canonical_teacher_mutated": False,
    }
    evidence = {
        "provenance": provenance,
        "central_order": central_order,
        "central_path_auc_order": central_order_result["path_auc_order"],
        "central_safe_mask_sha256": _tensor_bit_sha256(
            central_order_result["order_safe_equivalence_mask"]
        ),
        "central_ordinal_sha256": _tensor_bit_sha256(central_scores),
        "central_mplus_sha256": _tensor_bit_sha256(
            central_projection["teacher_matrix_mplus"]
        ),
        "replay_orders": replay_orders,
        "replay_path_auc_orders": replay_path_auc_orders,
        "replay_safe_masks_sha256": _tensor_bit_sha256(replay_safe_masks),
        "replay_ordinal_sha256": _tensor_bit_sha256(replay_scores),
        "replay_mplus_sha256": _tensor_bit_sha256(replay_mplus),
        "replay_mminus_sha256": _tensor_bit_sha256(replay_mminus),
        "replay_advantage_sha256": _tensor_bit_sha256(replay_advantage),
    }
    return {
        "schema": SCHEMA,
        "policy": policy,
        "lexicographic_order": list(POLICY_ORDERS[policy]),
        "selected_action_index": int(central_order[0]),
        "ordered_action_indices": central_order,
        "path_auc_ordered_action_indices": central_order_result[
            "path_auc_order"
        ],
        "order_safe_equivalence_mask": central_order_result[
            "order_safe_equivalence_mask"
        ],
        "order_safe_equivalence_action_indices": central_order_result[
            "order_safe_equivalence_action_indices"
        ],
        "deferred_equivalent_action_indices": central_order_result[
            "deferred_equivalent_action_indices"
        ],
        "semantic_winner_action_index": central_order_result[
            "semantic_winner_action_index"
        ],
        "semantic_tiebreak_considered": central_order_result[
            "semantic_tiebreak_considered"
        ],
        "semantic_tiebreak_changed_order": central_order_result[
            "semantic_tiebreak_changed_order"
        ],
        "ordinal_joint_returns": central_scores,
        "central_projection": central_projection,
        "replay_selected_action_indices": replay_selected,
        "replay_ordered_action_indices": replay_orders,
        "replay_path_auc_ordered_action_indices": replay_path_auc_orders,
        "replay_order_safe_equivalence_mask": replay_safe_masks,
        "replay_order_safe_equivalence_action_indices": replay_safe_indices,
        "replay_deferred_equivalent_action_indices": replay_deferred_indices,
        "replay_semantic_winner_action_indices": replay_semantic_winner,
        "replay_semantic_tiebreak_considered": replay_semantic_considered,
        "replay_semantic_tiebreak_changed_order": replay_semantic_changed,
        "replay_ordinal_joint_returns": replay_scores,
        "replay_teacher_matrix_mplus": replay_mplus,
        "replay_teacher_matrix_mminus": replay_mminus,
        "replay_teacher_matrix_advantage": replay_advantage,
        "outside_central_pair_order_checks": central_outside_pairs,
        "outside_replay_pair_order_checks": replay_outside_pairs,
        "outside_path_auc_order_preserved": True,
        "provenance": provenance,
        "policy_sha256": _canonical_sha256(evidence),
    }


def build_path_auc_semantic_lexicographic_tiebreak(
    sample: Mapping[str, Any],
    *,
    transition_novelty_by_seed: Any,
    room_novelty_by_seed: Any,
    train_return_iqr: float,
    source: str = "<sample>",
) -> Dict[str, Any]:
    """Return both frozen semantic policies without changing canonical labels."""

    if not isinstance(sample, Mapping):
        raise TypeError(f"{source}: sample must be a mapping")
    frozen_iqr = float(train_return_iqr)
    if not math.isfinite(frozen_iqr) or frozen_iqr < 0.0:
        raise ValueError(f"{source}: train_return_iqr must be finite/non-negative")
    before = _protected_hashes(sample, source=source)
    contract = _validate_complete_path_auc_table(sample, source=source)
    transition = _novelty_table(
        transition_novelty_by_seed,
        name="transition_novelty_by_seed",
        action_count=int(contract["action_count"]),
        replay_count=int(contract["replay_count"]),
        source=source,
    )
    room = _novelty_table(
        room_novelty_by_seed,
        name="room_novelty_by_seed",
        action_count=int(contract["action_count"]),
        replay_count=int(contract["replay_count"]),
        source=source,
    )
    noise = _noise_equivalence(
        contract["returns_by_replay"], train_return_iqr=frozen_iqr
    )
    policies = {
        policy: _build_policy(
            sample,
            contract,
            noise,
            transition_by_replay=transition,
            room_by_replay=room,
            policy=policy,
        )
        for policy in (
            POLICY_TRANSITION_NOVELTY,
            POLICY_ROOM_NOVELTY,
        )
    }
    after = _protected_hashes(sample, source=source)
    if after != before:
        raise RuntimeError(f"{source}: canonical teacher payload was mutated")

    noise_provenance = {
        "reference_action": "lowest_table_index_among_exact_central_mean_maxima",
        "central_gap_formula": "best_central_mean-action_central_mean",
        "paired_replay_gap_formula": "best_action_replay-action_replay",
        "deviation_formula": "abs(paired_replay_gap-central_gap)",
        "quantile": REPLAY_QUANTILE_METHOD,
        "halfwidth_formula": "torch_linear_q95(deviation)+epsilon_num",
        "epsilon_num_formula": "1e-6*max(1,source_train_return_iqr)",
        "source_train_return_iqr": frozen_iqr,
        "epsilon_num": noise["epsilon_num"],
        "membership_rule": "central_gap<=action_noise_halfwidth",
    }
    evidence = {
        "schema": SCHEMA,
        "joint_action_hash": sample["joint_action_hash"],
        "selection_seed_panel_sha256": sample[
            "selection_seed_panel_sha256"
        ],
        "canonical_field_sha256": before,
        "path_auc_by_replay_sha256": _tensor_bit_sha256(
            contract["returns_by_replay"]
        ),
        "transition_novelty_by_seed_sha256": _tensor_bit_sha256(transition),
        "room_novelty_by_seed_sha256": _tensor_bit_sha256(room),
        "transition_novelty_sha256": _tensor_bit_sha256(
            transition.mean(dim=1)
        ),
        "room_novelty_sha256": _tensor_bit_sha256(room.mean(dim=1)),
        "central_gap_sha256": _tensor_bit_sha256(
            noise["central_gap_from_best"]
        ),
        "halfwidth_sha256": _tensor_bit_sha256(
            noise["action_noise_halfwidth"]
        ),
        "equivalence_mask_sha256": _tensor_bit_sha256(
            noise["equivalence_mask"]
        ),
        "noise_provenance": noise_provenance,
        "policy_sha256": {
            POLICY_TRANSITION_NOVELTY: policies[
                POLICY_TRANSITION_NOVELTY
            ]["policy_sha256"],
            POLICY_ROOM_NOVELTY: policies[POLICY_ROOM_NOVELTY][
                "policy_sha256"
            ],
        },
        "policy_blending_allowed": False,
        "posthoc_policy_selection_allowed": False,
        "canonical_teacher_mutated": False,
    }
    return {
        "schema": SCHEMA,
        "path_auc": {
            key: value
            for key, value in noise.items()
            if key != "epsilon_num"
        },
        "epsilon_num": noise["epsilon_num"],
        "transition_novelty_by_seed": transition,
        "room_novelty_by_seed": room,
        "transition_novelty": transition.mean(dim=1),
        "room_novelty": room.mean(dim=1),
        "policies": policies,
        "policy_order_is_preregistered": True,
        "policy_blending_allowed": False,
        "posthoc_policy_selection_allowed": False,
        "canonical_field_sha256": before,
        "canonical_teacher_mutated": False,
        "provenance": noise_provenance,
        "bundle_sha256": _canonical_sha256(evidence),
    }


def _validated_privileged_semantic_outcomes(
    sample: Mapping[str, Any], *, source: str
) -> torch.Tensor:
    required = (
        "privileged_semantic_joint_outcome_schema",
        "privileged_semantic_joint_component_names",
        "privileged_semantic_joint_outcomes_by_seed",
        "privileged_semantic_joint_outcome_provenance",
        "privileged_semantic_joint_outcome_sha256",
        "privileged_semantic_grid_sha256",
        "privileged_semantic_input_used_for_label",
        "privileged_semantic_gt_label",
        "privileged_semantic_student_input_allowed",
    )
    _require_fields(sample, required, source=source)
    if sample["privileged_semantic_joint_outcome_schema"] != (
        PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA
    ):
        raise ValueError(f"{source}: privileged semantic outcome schema drifted")
    component_names = [
        str(value)
        for value in sample["privileged_semantic_joint_component_names"]
    ]
    if component_names != list(PRIVILEGED_SEMANTIC_COMPONENT_NAMES):
        raise ValueError(
            f"{source}: privileged semantic component_names must be exactly "
            f"{list(PRIVILEGED_SEMANTIC_COMPONENT_NAMES)}"
        )
    if sample["privileged_semantic_input_used_for_label"] is not False or sample[
        "privileged_semantic_gt_label"
    ] is not True or sample["privileged_semantic_student_input_allowed"] is not False:
        raise ValueError(f"{source}: privileged semantic label boundary drifted")
    if not _is_sha256(sample["privileged_semantic_grid_sha256"]):
        raise ValueError(f"{source}: privileged semantic grid hash must be SHA-256")

    actions = torch.as_tensor(
        sample["joint_action_columns"], dtype=torch.long
    ).detach().cpu()
    replay_count = int(sample["rank_replay_repeat_count"])
    outcomes_raw = sample["privileged_semantic_joint_outcomes_by_seed"]
    if not isinstance(outcomes_raw, torch.Tensor):
        raise TypeError(
            f"{source}: privileged semantic outcomes must be a serialized tensor"
        )
    outcomes = outcomes_raw.detach().cpu()
    if outcomes.dtype != torch.float64 or tuple(outcomes.shape) != (
        int(actions.shape[0]),
        replay_count,
        len(PRIVILEGED_SEMANTIC_COMPONENT_NAMES),
    ):
        raise ValueError(
            f"{source}: privileged semantic outcomes must be float64 [A,R,2]"
        )
    if not bool(torch.isfinite(outcomes).all()) or bool((outcomes < 0.0).any()):
        raise ValueError(
            f"{source}: privileged semantic novelty counts must be finite/non-negative"
        )

    provenance = sample["privileged_semantic_joint_outcome_provenance"]
    if not isinstance(provenance, Mapping):
        raise TypeError(
            f"{source}: privileged semantic outcome provenance must be a mapping"
        )
    expected_provenance = {
        "schema": PRIVILEGED_SEMANTIC_OUTCOME_SCHEMA,
        "axes": [
            "joint_action",
            "selection_replay",
            "component",
        ],
        "component_names": list(PRIVILEGED_SEMANTIC_COMPONENT_NAMES),
        "joint_action_hash": sample["joint_action_hash"],
        "selection_seed_panel_sha256": sample[
            "selection_seed_panel_sha256"
        ],
        "privileged_semantic_grid_sha256": sample[
            "privileged_semantic_grid_sha256"
        ],
        "opened_cell_support": (
            "unique_union_of_active_decision_pockets_unknown_before_"
            "and_known_at_branch_deadline"
        ),
        "overlapping_pockets_count_once_per_joint_action_replay": True,
        "semantic_input_used_for_label": False,
        "privileged_gt_label": True,
        "student_input_allowed": False,
        "derived_from_existing_selection_rollouts": True,
        "additional_rollout_count": 0,
        "canonical_teacher_mutated": False,
    }
    if dict(provenance) != expected_provenance:
        raise ValueError(f"{source}: privileged semantic provenance drifted")
    expected_hash = _canonical_sha256(
        {
            "provenance": expected_provenance,
            "outcomes": outcomes.tolist(),
        }
    )
    if sample["privileged_semantic_joint_outcome_sha256"] != expected_hash:
        raise ValueError(
            f"{source}: privileged semantic outcome hash is not reproducible"
        )
    return outcomes


def validate_materialized_path_auc_semantic_lexicographic_tiebreak(
    sample: Mapping[str, Any],
    *,
    source: str = "<sample>",
) -> Dict[str, Any]:
    """Independently rebuild and bit-validate a materialized lexical bundle."""

    if not isinstance(sample, Mapping):
        raise TypeError(f"{source}: sample must be a mapping")
    if MATERIALIZED_BUNDLE_KEY not in sample:
        raise KeyError(f"{source}: missing {MATERIALIZED_BUNDLE_KEY}")
    materialized = sample[MATERIALIZED_BUNDLE_KEY]
    if not isinstance(materialized, Mapping):
        raise TypeError(f"{source}: materialized lexical bundle must be a mapping")
    provenance = materialized.get("provenance")
    if not isinstance(provenance, Mapping):
        raise TypeError(f"{source}: materialized bundle provenance must be a mapping")
    if "source_train_return_iqr" not in provenance:
        raise KeyError(
            f"{source}: materialized bundle provenance lacks source_train_return_iqr"
        )
    raw_iqr = provenance["source_train_return_iqr"]
    if isinstance(raw_iqr, bool):
        raise TypeError(f"{source}: source_train_return_iqr cannot be boolean")
    try:
        source_train_return_iqr = float(raw_iqr)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{source}: source_train_return_iqr must be numeric"
        ) from exc
    if not math.isfinite(source_train_return_iqr) or source_train_return_iqr < 0.0:
        raise ValueError(
            f"{source}: source_train_return_iqr must be finite/non-negative"
        )

    outcomes = _validated_privileged_semantic_outcomes(sample, source=source)
    # Check the two directly materialized semantic tables before derived
    # policy/hash fields.  Otherwise a synchronized source-table tamper can be
    # reported first as a less-informative bundle_sha256 drift even though the
    # primary mismatch is in the serialized float64 evidence itself.
    for component_index, bundle_key in enumerate(
        ("transition_novelty_by_seed", "room_novelty_by_seed")
    ):
        if bundle_key not in materialized:
            raise KeyError(f"{source}: materialized bundle lacks {bundle_key}")
        _assert_recursive_bit_equal(
            materialized[bundle_key],
            outcomes[..., component_index],
            path=f"{MATERIALIZED_BUNDLE_KEY}.{bundle_key}",
            source=source,
        )
    rebuilt = build_path_auc_semantic_lexicographic_tiebreak(
        sample,
        transition_novelty_by_seed=outcomes[..., 0],
        room_novelty_by_seed=outcomes[..., 1],
        train_return_iqr=source_train_return_iqr,
        source=f"{source}:independent_rebuild",
    )
    _assert_recursive_bit_equal(
        materialized,
        rebuilt,
        path=MATERIALIZED_BUNDLE_KEY,
        source=source,
    )
    return {
        "schema": SCHEMA,
        "status": "PASS",
        "materialized_key": MATERIALIZED_BUNDLE_KEY,
        "component_names": list(PRIVILEGED_SEMANTIC_COMPONENT_NAMES),
        "action_count": int(outcomes.shape[0]),
        "selection_replay_count": int(outcomes.shape[1]),
        "source_train_return_iqr": source_train_return_iqr,
        "privileged_semantic_joint_outcome_sha256": sample[
            "privileged_semantic_joint_outcome_sha256"
        ],
        "bundle_sha256": rebuilt["bundle_sha256"],
        "recursive_dtype_shape_bit_exact": True,
        "canonical_teacher_mutated": False,
    }


validate_path_auc_semantic_lexicographic_tiebreak = (
    validate_materialized_path_auc_semantic_lexicographic_tiebreak
)


__all__ = [
    "MATERIALIZED_BUNDLE_KEY",
    "POLICY_ORDERS",
    "POLICY_ROOM_NOVELTY",
    "POLICY_TRANSITION_NOVELTY",
    "REPLAY_QUANTILE",
    "SCHEMA",
    "build_path_auc_semantic_lexicographic_tiebreak",
    "validate_materialized_path_auc_semantic_lexicographic_tiebreak",
    "validate_path_auc_semantic_lexicographic_tiebreak",
]
